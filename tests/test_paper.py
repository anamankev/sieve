"""The paper's operator and field table lists exactly what the formula language accepts."""

from __future__ import annotations

import re
from pathlib import Path

from sieve import dsl

SECTIONS = Path(__file__).resolve().parents[1] / "docs" / "paper" / "sections"


def test_operator_table_matches_the_language() -> None:
    text = (SECTIONS / "appendix.tex").read_text(encoding="utf-8").replace("\\_", "_")
    table = text[text.index("Class & Operators") : text.index("\\label{tab:ops}")]
    named = {n.upper() for n in re.findall(r"\\texttt\{(\w+)\}", table)}
    assert named == {k.upper() for k in dsl.OPERATORS} | {f.upper() for f in dsl.FIELDS}
    body = (SECTIONS / "method.tex").read_text(encoding="utf-8")
    assert f"a formula built from {len(dsl.OPERATORS)} operators" in body
