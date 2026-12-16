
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
        Candidate IG values in configuration order.
        Negative values are retained.
    """
    if objective not in ("rubric", "items"):
        raise ValueError(
            f"Unknown information-gain objective: {objective!r}."
        )

    candidate_set = set(candidates)

    if len(candidate_set) != len(candidates) or len(candidate_set) < 2:
        raise ValueError(
            "IG scoring requires at least two distinct candidates."
        )

    if (
        candidate_set & set(known)
        or candidate_set | set(known) != set(estimator.item_cols)
    ):
        raise ValueError(
            "Known and remaining items must partition "
            "the configured current items."
        )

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

        hypotheses[item] = [
            {**known, item: int(v)}
            for v in classes
        ]

    def expected_entropies(
        target: str,
        considered: Sequence[str],
    ) -> dict[str, float]:
        # Batch all hypothetical states for this target
        # in one predict_proba call.
        states = [
            state
            for item in considered
            for state in hypotheses[item]
        ]

        _, p = estimator.predict_proba(target, states, past)
        h = entropy(p)

        output: dict[str, float] = {}
        offset = 0

        for item in considered:
            k = len(response_probs[item])

            output[item] = float(
                np.dot(
                    response_probs[item],
                    h[offset:offset + k],
                )
            )

            offset += k

        return output

    if objective == "rubric":
        _, p = estimator.predict_proba(
            estimator.overall_col, [known], past
        )

        before = float(entropy(p[0]))
        after = expected_entropies(estimator.overall_col, ordered)

        return {
            item: before - after[item]
            for item in ordered
        }

    scores = dict.fromkeys(ordered, 0.0)

    for target in ordered:
        others = [item for item in ordered if item != target]
        after = expected_entropies(target, others)

        for item in others:
            scores[item] += baseline_entropy[target] - after[item]

    return {
        item: score / (len(ordered) - 1)
        for item, score in scores.items()
    }