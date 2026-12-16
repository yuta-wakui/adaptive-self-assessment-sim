
"""Information gain scoring for adaptive question selection.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

from adaptive_self_assessment.components.probability_estimator import (
    MaskedProbabilityEstimator,
)


def entropy(
    probabilities: np.ndarray,
) -> np.ndarray | np.float64:
    """Compute Shannon entropy in nats along the last axis.

    Parameters
    ----------
    probabilities : np.ndarray
        One distribution or a batch of distributions.
        Each distribution must sum to one.

    Returns
    -------
    np.ndarray or np.float64
        Entropy for each distribution.
        A scalar is returned for a single distribution.

    Raises
    ------
    ValueError
        If the input contains invalid probability distributions.
    """
    p = np.asarray(probabilities, dtype=float)

    if (
        p.ndim == 0
        or p.shape[-1] == 0
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid probability distribution.")

    if (
        np.any(p < 0)
        or not np.allclose(p.sum(axis=-1), 1.0)
    ):
        raise ValueError(
            "Probabilities must be nonnegative and sum to one."
        )

    # Handle zero probabilities using the convention 0 * log(0) = 0.
    log_p = np.zeros_like(p)
    np.log(p, out=log_p, where=p > 0)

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

    Conditional probabilities are estimated directly from fitted models.
    Actual and complemented responses are treated equally.

    Parameters
    ----------
    estimator : MaskedProbabilityEstimator
        Probability models fitted only on the current training fold.
    candidates : Sequence[str]
        Current unanswered and unimputed items.
        At least two distinct candidates are required.
    known : Mapping[str, int]
        Actual and complemented current item values.
    past : Optional[Mapping[str, int]]
        Always-available past DSA features (empty for SSA).
    objective : str
        "rubric" for overall assessment entropy or "items" for mean
        entropy of the other remaining items, excluding the candidate
        itself.

    Returns
    -------
    dict[str, float]
        Candidate information-gain scores in configuration order.
        Scores are expressed in nats. Negative values are retained.

    Raises
    ------
    ValueError
        If the objective is unsupported, fewer than two distinct
        candidates are provided, or the current response state
        does not partition the configured items.
    """
    # Validate the information-gain objective.
    if objective not in ("rubric", "items"):
        raise ValueError(
            f"Unknown information-gain objective: {objective!r}."
        )

    # Validate the candidate set.
    candidate_set = set(candidates)

    if len(candidate_set) != len(candidates) or len(candidate_set) < 2:
        raise ValueError(
            "IG scoring requires at least two distinct candidates."
        )

    # Known and remaining items must form a disjoint partition.
    if (
        candidate_set & set(known)
        or candidate_set | set(known) != set(estimator.item_cols)
    ):
        raise ValueError(
            "Known and remaining items must partition "
            "the configured current items."
        )

    # Preserve the configuration order for deterministic tie-breaking.
    ordered = [
        item for item in estimator.item_cols
        if item in candidate_set
    ]

    response_probs: dict[str, np.ndarray] = {}
    hypotheses: dict[str, list[dict[str, int]]] = {}
    baseline_entropy: dict[str, float] = {}

    # Estimate candidate response probabilities and generate
    # hypothetical response states without modifying the known state.
    for item in ordered:
        classes, p = estimator.predict_proba(
            item,
            [known],
            past,
        )

        response_probs[item] = p[0]
        baseline_entropy[item] = float(entropy(p[0]))

        hypotheses[item] = [
            {**known, item: int(v)}
            for v in classes
        ]

    def expected_entropies(
        target: str,
        candidate_items: Sequence[str],
    ) -> dict[str, float]:
        """Compute expected posterior entropy for each candidate item.

        Parameters
        ----------
        target : str
            Item or overall assessment whose entropy is evaluated.
        candidate_items : Sequence[str]
            Candidate questions to evaluate.

        Returns
        -------
        dict[str, float]
            Expected posterior entropy in nats for each candidate.
        """
        # Batch all hypothetical response states for the target.
        states = [
            state
            for item in candidate_items
            for state in hypotheses[item]
        ]

        _, p = estimator.predict_proba(
            target,
            states,
            past,
        )

        h = entropy(p)

        output: dict[str, float] = {}
        offset = 0

        # Weight each posterior entropy by its response probability.
        for item in candidate_items:
            k = len(response_probs[item])

            output[item] = float(
                np.dot(
                    response_probs[item],
                    h[offset:offset + k],
                )
            )

            offset += k

        return output

    # ---------------------------------------------------------
    # Rubric-Based Information Gain
    # ---------------------------------------------------------
    if objective == "rubric":
        # Estimate the current overall assessment distribution.
        _, p = estimator.predict_proba(
            estimator.overall_col,
            [known],
            past,
        )

        prior_entropy = float(entropy(p[0]))

        expected_posterior_entropies = expected_entropies(
            estimator.overall_col,
            ordered,
        )

        return {
            item: prior_entropy - expected_posterior_entropies[item]
            for item in ordered
        }

    # ---------------------------------------------------------
    # Inter-Item Information Gain (Unanswered)
    # ---------------------------------------------------------

    # Accumulate entropy reductions across the other remaining items.
    scores = dict.fromkeys(ordered, 0.0)

    for target in ordered:
        # Exclude the prediction target from candidate questions.
        candidate_items = [
            item for item in ordered
            if item != target
        ]

        expected_posterior_entropies = expected_entropies(
            target,
            candidate_items,
        )

        prior_entropy = baseline_entropy[target]

        for item in candidate_items:
            scores[item] += (
                prior_entropy
                - expected_posterior_entropies[item]
            )

    # Compute the mean information gain for each candidate.
    return {
        item: score / (len(ordered) - 1)
        for item, score in scores.items()
    }


@dataclass
class IGDiagnostics:
    """Accumulate candidate-score diagnostics for one respondent.

    Single-candidate steps bypass scoring and are not counted
    as scored steps.

    Attributes
    ----------
    scored_steps : int
        Number of selection steps in which IG scores were computed.
    candidate_scores : int
        Total number of evaluated candidate scores.
    negative_scores : int
        Number of strictly negative candidate scores.
    all_negative_steps : int
        Number of selection steps in which all candidate scores
        were negative.
    score_sum : float
        Sum of all evaluated candidate scores.
    min_score : Optional[float]
        Minimum observed candidate score.
        None if no scores have been recorded.
    bypassed_steps : int
        Number of selection steps that bypassed IG scoring because
        only one candidate remained.
    """

    scored_steps: int = 0
    candidate_scores: int = 0
    negative_scores: int = 0
    all_negative_steps: int = 0
    score_sum: float = 0.0
    min_score: Optional[float] = None
    bypassed_steps: int = 0

    def record(
        self,
        scores: Mapping[str, float],
    ) -> None:
        """Record unmodified candidate scores for one selection step.

        Parameters
        ----------
        scores : Mapping[str, float]
            Candidate names and finite information-gain scores.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If no candidate scores are provided or any score
            is not finite.
        """
        values = list(scores.values())

        if not values or not np.isfinite(values).all():
            raise ValueError(
                "IG diagnostics require finite candidate scores."
            )

        # Compute diagnostic statistics for the current step.
        n_negative = sum(value < 0 for value in values)
        step_min_score = min(values)

        # Accumulate counts and score statistics.
        self.scored_steps += 1
        self.candidate_scores += len(values)
        self.negative_scores += n_negative

        self.all_negative_steps += int(
            n_negative == len(values)
        )

        self.score_sum += sum(values)

        # Update the minimum score observed across all steps.
        self.min_score = (
            step_min_score
            if self.min_score is None
            else min(self.min_score, step_min_score)
        )

    def as_dict(self) -> dict[str, int | float | None]:
        """Return flat diagnostic fields for per-user CSV logs.

        Rates and mean scores are undefined when their corresponding
        denominators are zero.

        Returns
        -------
        dict[str, int | float | None]
            Counts, rates, minimum, sum and mean of evaluated
            candidate scores.
        """
        n = self.candidate_scores

        return {
            "ig_scored_steps": self.scored_steps,
            "ig_candidate_scores": n,
            "ig_negative_scores": self.negative_scores,
            "ig_negative_rate": (
                self.negative_scores / n
                if n
                else None
            ),
            "ig_all_negative_steps": self.all_negative_steps,
            "ig_all_negative_step_rate": (
                self.all_negative_steps / self.scored_steps
                if self.scored_steps
                else None
            ),
            "ig_score_sum": self.score_sum,
            "ig_min_score": self.min_score,
            "ig_mean_score": (
                self.score_sum / n
                if n
                else None
            ),
            "ig_bypassed_steps": self.bypassed_steps,
        }