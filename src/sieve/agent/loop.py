# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Modified for sieve, 2026: the generate -> code -> evaluate -> feedback loop becomes
# propose formula -> parse -> score on dev -> log every trial -> novelty gate -> feedback.
"""The discovery loop, independent of any LLM framework.

`llm` is any async callable (system, user) -> reply text, so the loop runs under NVIDIA NeMo
Agent Toolkit (sieve.agent.nat_workflow), a plain HTTP client, or a scripted fake in tests.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx
import numpy as np

from sieve import dsl, novelty, research
from sieve.agent import prompts
from sieve.ops import Array
from sieve.panel import Panel
from sieve.registry import Period, Registry

log = logging.getLogger("sieve.agent")

LLM = Callable[[str, str], Awaitable[str]]
HISTORY_IN_PROMPT = 12  # best scored formulas shown back to the model
REJECTED_IN_PROMPT = 8  # most recent parse failures shown back


@dataclass
class Accepted:
    score: research.Score
    hypothesis: str
    ranks: Array = field(repr=False)  # float16 daily ranks: 1/4 the memory, ample for correlation


@dataclass
class DiscoveryState:
    scored: list[research.Score] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)
    accepted: list[Accepted] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    fingerprints: novelty.FingerprintCache = field(default_factory=novelty.FingerprintCache)


def _history(state: DiscoveryState) -> list[dict[str, float | str]]:
    ranked = sorted(
        state.scored,
        key=lambda s: s.backtest.sharpe_net if np.isfinite(s.backtest.sharpe_net) else -1e9,
        reverse=True,
    )
    return [s.for_prompt() for s in ranked[:HISTORY_IN_PROMPT]]


Proposer = Callable[[DiscoveryState, int], Awaitable[list[prompts.Proposal]]]
"""A proposal source: (state, iteration) -> proposals. An empty list skips the iteration."""


OUTAGE_PAUSE_S = 600.0  # a provider outage that outlasts the client's retries: wait, then go on
MAX_OUTAGES = 6  # consecutive outages (about an hour) before the run stops


def llm_proposer(
    llm: LLM, dev: Panel, registry: Registry, *, per_iteration: int, theme: str
) -> Proposer:
    outages = 0

    async def propose(st: DiscoveryState, it: int) -> list[prompts.Proposal]:
        nonlocal outages
        prompt = prompts.build_prompt(
            per_iteration,
            _history(st),
            st.rejected[-REJECTED_IN_PROMPT:],
            theme,
            fields=dev.available_fields,
            universe=dev.universe_note,
            quantile=dev.quantile,
            overexplored=novelty.overexplored_fields(
                novelty.registry_formulas(registry, Period.DEV), dev.available_fields
            ),
        )
        prompts.assert_prompt_safe(prompt)
        try:
            reply = await llm(prompts.SYSTEM, prompt)
        except httpx.HTTPError as e:
            outages += 1
            if outages >= MAX_OUTAGES:
                raise
            log.warning(
                "provider unavailable (%s); pausing %.0f s", type(e).__name__, OUTAGE_PAUSE_S
            )
            await asyncio.sleep(OUTAGE_PAUSE_S)
            return []
        outages = 0
        proposals = prompts.parse_proposals(reply)
        if not proposals:
            st.rejected.append(("(reply)", "no JSON array of {name, formula, hypothesis} found"))
        return proposals

    return propose


async def discover(
    llm: LLM,
    dev: Panel,
    registry: Registry,
    *,
    iterations: int,
    per_iteration: int = 5,
    theme: str = "any economically motivated price, volume or liquidity effect",
    state: DiscoveryState | None = None,
    max_trials: int | None = None,
    deadline: float | None = None,
) -> DiscoveryState:
    """Run the loop with the LLM as the proposal source."""
    proposer = llm_proposer(llm, dev, registry, per_iteration=per_iteration, theme=theme)
    return await discover_with(
        proposer,
        dev,
        registry,
        iterations=iterations,
        state=state,
        max_trials=max_trials,
        deadline=deadline,
    )


async def discover_with(
    proposer: Proposer,
    dev: Panel,
    registry: Registry,
    *,
    iterations: int,
    state: DiscoveryState | None = None,
    max_trials: int | None = None,
    deadline: float | None = None,
) -> DiscoveryState:
    """Run the loop on the dev panel. With max_trials, stop once the registry holds that many
    dev trials, so ablation arms get equal budgets. Every scored formula is logged as a dev trial.

    The parse, duplicate, scoring, dev-gate and logging steps are the same for every proposer.
    """
    st = state or DiscoveryState()
    mask = dev.scored_mask()
    logged = len(novelty.registry_formulas(registry, Period.DEV))
    st.fingerprints.warm(novelty.registry_formulas(registry, Period.DEV), dev)
    for it in range(1, iterations + 1):
        if max_trials is not None and logged >= max_trials:
            break
        if deadline is not None and time.monotonic() >= deadline:
            log.info(
                "time budget reached after %d dev trials; a rerun resumes from the log", logged
            )
            break
        proposals = await proposer(st, it)
        if not proposals:
            continue
        for prop in proposals:
            if max_trials is not None and logged >= max_trials:
                break
            try:
                node = dsl.parse(prop.formula, dev.available_fields)
            except dsl.FormulaError as e:
                st.rejected.append((prop.formula[:120], str(e)))
                continue
            fid = dsl.formula_id(node)
            if fid in st.seen:
                st.rejected.append((dsl.canonical(node), "already scored"))
                continue
            st.seen.add(fid)
            try:
                score, sig = research.score(node, dev, Period.DEV)
            except (ValueError, FloatingPointError) as e:  # defensive: an op refused its input
                st.rejected.append((prop.formula[:120], f"evaluation failed: {e}"))
                continue
            fp = novelty.fingerprint(sig, dev)
            dup = st.fingerprints.duplicate_of(fp)
            record = {**score.record(), "hypothesis": prop.hypothesis, "iteration": it}
            if dup is not None:  # still a trial for the FDR family, but never a candidate
                registry.log_trial({**record, "duplicate_of": dup})
                logged += 1
                st.scored.append(score)
                st.rejected.append((score.formula, f"duplicate of {dup}"))
                continue
            registry.log_trial(record)
            logged += 1
            st.fingerprints.add(score.formula_id, score.formula, fp)
            st.scored.append(score)
            if not research.passes_dev(score):
                continue
            ranks = research.daily_ranks(sig, mask)
            corr = max(
                (abs(research.rank_correlation(ranks, a.ranks)) for a in st.accepted),
                default=0.0,
            )
            if corr > research.NOVELTY_MAX_CORR:
                st.rejected.append(
                    (score.formula, f"duplicates an accepted signal (corr {corr:.2f})")
                )
                continue
            st.accepted.append(Accepted(score, prop.hypothesis, ranks))
            log.info("accepted %s", score.formula)
        log.info(
            "iteration %d: %d scored, %d accepted in total", it, len(st.scored), len(st.accepted)
        )
    return st
