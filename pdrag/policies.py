"""Explicit experiment interventions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    trigger: str = "strt"
    query: str = "attention"
    ranking: str = "semantic"
    final: str = "dispersion"
    reference: bool = False


POLICIES = {
    "pdrag": Policy(),
    "reference": Policy("dispersion", "reference", "dispersion", reference=True),
    "reference_semantic": Policy("dispersion", "reference", "semantic", reference=True),
    "reference_strt": Policy("strt", "reference", "dispersion", reference=True),
    "reference_qrsr": Policy("dispersion", "maximum", "semantic", reference=True),
    "without_strt": Policy(trigger="always"),
    "without_reformulation": Policy(query="original"),
    "without_reranking": Policy(ranking="bm25"),
    "without_dispersion": Policy(final="energy"),
    "reasoning_only": Policy(final="reasoning"),
    "knowledge_only": Policy(final="knowledge"),
}
