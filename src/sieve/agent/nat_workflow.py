# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Modified for sieve, 2026: registers sieve's discovery loop as a NeMo Agent Toolkit workflow.
"""NeMo Agent Toolkit registration: `nat run --config_file configs/sieve.yml --input "..."`.

Installed with the `agent` extra. The loop itself lives in sieve.agent.loop.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from pydantic import Field

from sieve import panel
from sieve.agent import loop
from sieve.registry import Period, Registry, Splits


class SieveDiscoveryConfig(FunctionBaseConfig, name="sieve_discovery"):  # type: ignore[call-arg]
    llm_name: str = Field(description="LLM used to propose formulas")
    panel_cache: str = Field(description="Directory from `sieve build-panel`")
    runs_dir: str = Field(default="runs", description="Registry and outputs")
    iterations: int = Field(default=10)
    per_iteration: int = Field(default=5)


@register_function(
    config_type=SieveDiscoveryConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN]
)
async def sieve_discovery(config: SieveDiscoveryConfig, builder: Builder) -> AsyncIterator[Any]:
    llm = await builder.get_llm(config.llm_name, wrapper_type=LLMFrameworkEnum.LANGCHAIN)

    async def ask(system: str, user: str) -> str:
        resp = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=user)])
        return str(resp.content)

    async def run(theme: str) -> str:
        dev = panel.load(Path(config.panel_cache)).window(Period.DEV, Splits())
        reg = Registry(Path(config.runs_dir) / "registry")
        st = await loop.discover(
            ask,
            dev,
            reg,
            iterations=config.iterations,
            per_iteration=config.per_iteration,
            theme=theme or "any economically motivated effect",
        )
        return json.dumps(
            [{"formula": a.score.formula, "hypothesis": a.hypothesis} for a in st.accepted]
        )

    yield FunctionInfo.from_fn(
        run, description="Propose, score and gate signals on the dev period."
    )
