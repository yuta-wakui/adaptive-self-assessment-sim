"""Expected information gain for adaptive question selection.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

from adaptive_self_assessment.components.probability_estimator import MaskedProbabilityEstimator


def entropy(probabilities: np.ndarray) -> np.ndarray | np.float64:
    """Compute Shannon entropy in bits along the last axis.

    Parameters
    ----------
    probabilities : np.ndarray
        One distribution or a batch of distributions. Each row sums to one.

    Returns
    -------
    np.ndarray or np.float64
        Entropy for each distribution (a scalar for one distribution).
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim == 0 or p.shape[-1] == 0 or not np.isfinite(p).all():
        raise ValueError("Invalid probability distribution.")
    if np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1.0):
        raise ValueError("Probabilities must be nonnegative and sum to one.")
    log_p = np.zeros_like(p)
    np.log2(p, out=log_p, where=p > 0)
    return -np.sum(p * log_p, axis=-1)


def compute_information_gain(
    estimator: MaskedProbabilityEstimator,
    candidates: Sequence[str],
    known: Mapping[str, int],
    *,
    past: Optional[Mapping[str, int]] = None,
    objective: str = "rubric",
) -> dict[str, float]:
    """Score each candidate by directly estimated expected entropy reduction.

    Parameters
    ----------
    estimator : MaskedProbabilityEstimator
        Probability models fitted only on the current training fold.
    candidates : Sequence[str]
        Current unanswered and unimputed items. At least two are required.
    known : Mapping[str, int]
        Actual and complemented current item values, treated equally.
    past : Optional[Mapping[str, int]]
        Always-available past DSA features (empty for SSA).
    objective : str
        "rubric" for overall assessment entropy or "items" for mean entropy
        of the other remaining items, excluding the candidate itself.

    Returns
    -------
    dict[str, float]
        Candidate IG values in bits, in configuration order.
        Negative values are retained.
    """
    if objective not in ("rubric", "items"):
        raise ValueError(f"Unknown information-gain objective: {objective!r}.")
    candidate_set = set(candidates)
    if len(candidate_set) != len(candidates) or len(candidate_set) < 2:
        raise ValueError("IG scoring requires at least two distinct candidates.")
    if candidate_set & set(known) or candidate_set | set(known) != set(estimator.item_cols):
        raise ValueError("Known and remaining items must partition the configured current items.")

    ordered = [c for c in estimator.item_cols if c in candidate_set]
    response_probs: dict[str, np.ndarray] = {}
    hypotheses: dict[str, list[dict[str, int]]] = {}
    baseline_entropy: dict[str, float] = {}

    # q_i(v) = P(Q_i = v | current state), from the same direct model
    # used when predicting item i in a hypothetical response state.
    for item in ordered:
        classes, p = estimator.predict_proba(item, [known], past)
        response_probs[item] = p[0]
        baseline_entropy[item] = float(entropy(p[0]))
        hypotheses[item] = [{**known, item: int(v)} for v in classes]

    def expected_entropies(target: str, candidate_items: Sequence[str]) -> dict[str, float]:
        """Compute expected posterior entropy in bits for each candidate.

        Parameters
        ----------
        target : str
            Item or overall assessment whose entropy is evaluated.
        candidate_items : Sequence[str]
            Candidate questions to evaluate.

        Returns
        -------
        dict[str, float]
            Expected posterior entropy for each candidate.
        """
        # Batch all hypothetical states for this target in one predict_proba call.
        states = [state for item in candidate_items for state in hypotheses[item]]
        _, p = estimator.predict_proba(target, states, past)
        h = entropy(p)
        output: dict[str, float] = {}
        offset = 0
        for item in candidate_items:
            k = len(response_probs[item])
            output[item] = float(np.dot(response_probs[item], h[offset:offset + k]))
            offset += k
        return output

    if objective == "rubric":
        _, p = estimator.predict_proba(estimator.overall_col, [known], past)
        prior_entropy = float(entropy(p[0]))
        expected_posterior_entropies = expected_entropies(estimator.overall_col, ordered)
        return {item: prior_entropy - expected_posterior_entropies[item] for item in ordered}

    scores = dict.fromkeys(ordered, 0.0)
    for target in ordered:
        candidate_items = [item for item in ordered if item != target]
        expected_posterior_entropies = expected_entropies(target, candidate_items)
        for item in candidate_items:
            scores[item] += baseline_entropy[target] - expected_posterior_entropies[item]
    return {item: score / (len(ordered) - 1) for item, score in scores.items()}


@dataclass
class IGDiagnostics:
    """Accumulate candidate-score diagnostics for one respondent.

    Single-candidate steps bypass scoring and are not counted as scored steps.
    All score statistics are expressed in bits.

    Attributes
    ----------
    scored_steps : int
        Number of scored selection steps.
    candidate_scores : int
        Total number of candidate scores.
    negative_scores : int
        Number of strictly negative scores.
    all_negative_steps : int
        Number of steps with only negative candidate scores.
    score_sum : float
        Sum of all scores.
    min_score : Optional[float]
        Minimum of all scores, or None if no scores exist.
    bypassed_steps : int
        Number of single-candidate steps that bypassed scoring.
    negative_score_sum : float
        Sum of strictly negative scores.
    negative_min_score : Optional[float]
        Minimum negative score, or None if no negative scores exist.
    """

    scored_steps: int = 0
    candidate_scores: int = 0
    negative_scores: int = 0
    all_negative_steps: int = 0
    score_sum: float = 0.0
    min_score: Optional[float] = None
    bypassed_steps: int = 0
    negative_score_sum: float = 0.0
    negative_min_score: Optional[float] = None

    def record(self, scores: Mapping[str, float]) -> None:
        """Record the unmodified candidate scores for one selection step.

        Parameters
        ----------
        scores : Mapping[str, float]
            Candidate names and finite information-gain scores in bits.

        Raises
        ------
        ValueError
            If scores are empty or contain non-finite values.
        """
        values = [float(value) for value in scores.values()]
        if not values or not np.isfinite(values).all():
            raise ValueError("IG diagnostics require finite candidate scores.")

        negative_values = [value for value in values if value < 0]
        n_negative = len(negative_values)
        step_min_score = min(values)

        self.scored_steps += 1
        self.candidate_scores += len(values)
        self.negative_scores += n_negative
        self.all_negative_steps += int(n_negative == len(values))
        self.score_sum += sum(values)
        self.min_score = (
            step_min_score if self.min_score is None
            else min(self.min_score, step_min_score)
        )

        if negative_values:
            self.negative_score_sum += sum(negative_values)
            step_negative_min = min(negative_values)
            self.negative_min_score = (
                step_negative_min if self.negative_min_score is None
                else min(self.negative_min_score, step_negative_min)
            )

    def record_bypass(self) -> None:
        """Record one single-candidate step without computing scores."""
        self.bypassed_steps += 1

    def as_dict(self) -> dict[str, int | float | None]:
        """Return flat diagnostic fields suitable for per-user CSV logs.

        Returns
        -------
        dict[str, int | float | None]
            Counts, rates, and score statistics in bits. Undefined rates,
            means and minima are represented by None.
        """
        n = self.candidate_scores
        return {
            "ig_scored_steps": self.scored_steps,
            "ig_candidate_scores": n,
            "ig_negative_scores": self.negative_scores,
            "ig_negative_rate": self.negative_scores / n if n else None,
            "ig_all_negative_steps": self.all_negative_steps,
            "ig_all_negative_step_rate": (
                self.all_negative_steps / self.scored_steps
                if self.scored_steps else None
            ),
            "ig_score_sum": self.score_sum,
            "ig_min_score": self.min_score,
            "ig_mean_score": self.score_sum / n if n else None,
            "ig_bypassed_steps": self.bypassed_steps,
            "ig_negative_score_sum": self.negative_score_sum,
            "ig_negative_mean_score": (
                self.negative_score_sum / self.negative_scores
                if self.negative_scores else None
            ),
            "ig_negative_min_score": self.negative_min_score,
        }