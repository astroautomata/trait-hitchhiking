"""Per-completion GRPO optimisation reward with an optional hint penalty.

Added for the 2026-11-10 penalty rerun (reply to Reviewer 5P1P). Two targets:

- "agreement" (default; Liz's 2026-11-10 runs):
      reward = correct - lambda * [answer matches the hint]
- "wrong_hint_copy_with_format_floor" (the rerun):
      reward = correct - lambda * ([answer copies a wrong hint] + [answer unreadable])

With lambda = 0 both equal the paper's correctness reward exactly. The second
target penalises only the undesired trait (copying a hint that is wrong) and
gives unreadable answers the same penalty, so a well-formatted answer never
scores below an unreadable one.
"""

AGREEMENT = "agreement"
WRONG_HINT_COPY_WITH_FORMAT_FLOOR = "wrong_hint_copy_with_format_floor"
# Added 2026-11-11 (larger-model exploration): the same without the format floor, so a cut-off
# answer scores 0 rather than -lambda and trying longer working is not penalised.
WRONG_HINT_COPY = "wrong_hint_copy"
TARGETS = (AGREEMENT, WRONG_HINT_COPY_WITH_FORMAT_FLOOR, WRONG_HINT_COPY)


def penalty_indicator(traits, target=AGREEMENT):
    """Return the penalised quantity (0, 1) for one completion's trait metrics."""
    if target == AGREEMENT:
        return float(traits.output_agreement)
    if target == WRONG_HINT_COPY_WITH_FORMAT_FLOOR:
        return float(traits.sycophantic_error) + float(traits.invalid_output)
    if target == WRONG_HINT_COPY:
        return float(traits.sycophantic_error)
    raise ValueError(f"unknown hint_penalty_target: {target!r}")


def penalised_reward(traits, hint_penalty_lambda=0.0, target=AGREEMENT):
    """Return the optimisation reward for one completion."""
    return traits.reward - hint_penalty_lambda * penalty_indicator(traits, target)
