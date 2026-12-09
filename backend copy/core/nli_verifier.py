from __future__ import annotations

from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder


LABELS = ["contradiction", "entailment", "neutral"]


class NLIVerifier:
    """Local NLI classifier. Premise is source evidence; hypothesis is the claim."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small") -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name, max_length=512)

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        shifted = values - np.max(values, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        raw = self.model.predict(pairs, convert_to_numpy=True, show_progress_bar=False)
        scores = np.asarray(raw, dtype=np.float32)
        if scores.ndim == 1:
            scores = scores.reshape(1, -1)
        # The selected model's documented class order is contradiction, entailment, neutral.
        # Softmax converts logits into comparable probabilities.
        probabilities = self._softmax(scores)
        return [
            {
                "contradiction": float(row[0]),
                "entailment": float(row[1]),
                "neutral": float(row[2]),
            }
            for row in probabilities
        ]

    def classify(self, premise: str, hypothesis: str) -> dict[str, Any]:
        scores = self.score_pairs([(premise, hypothesis)])[0]
        label = max(scores, key=scores.get)
        return {"label": label, "scores": scores}


def decision_from_scores(
    best_entailment: float,
    best_contradiction: float,
    threshold: float = 0.70,
) -> str:
    if best_entailment >= threshold and best_contradiction >= threshold:
        return "conflicting_evidence"
    if best_contradiction >= threshold:
        return "contradicted"
    if best_entailment >= threshold:
        return "supported"
    return "insufficient_evidence"
