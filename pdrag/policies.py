"""Explicit experiment interventions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    trigger: str = "asrt"
    query: str = "attention"
    ranking: str = "semantic"
    final: str = "dispersion"
    reference: bool = False
    joint_query: bool = True
    normalize_salience: bool = True
    salient_tokens: int | None = None
    calibrated_threshold: bool = True


POLICIES = {
    "pdrag": Policy(),
    "reference": Policy("dispersion", "reference", "dispersion", reference=True),
    "dragin_bge": Policy(trigger="rind", query="qfs", final="seakr", joint_query=False),
    "reference_semantic": Policy("dispersion", "reference", "semantic", reference=True, joint_query=False),
    "reference_asrt": Policy("asrt", "reference", "dispersion", reference=True),
    "reference_qrsr": Policy("dispersion", "maximum", "semantic", reference=True),
    "pdrag_rind": Policy(trigger="rind_comparison"),
    "without_triggering": Policy(trigger="always"),
    "without_normalization": Policy(normalize_salience=False),
    "without_top_m": Policy(salient_tokens=1),
    "without_calibration": Policy(calibrated_threshold=False),
    "without_aggregation": Policy(query="maximum"),
    "without_reformulation": Policy(query="original"),
    "without_joint": Policy(joint_query=False),
    "without_reranking": Policy(ranking="bm25"),
    "without_dispersion": Policy(final="energy"),
    "reasoning_only": Policy(final="reasoning"),
    "knowledge_only": Policy(final="knowledge"),
}
