"""Score the frozen strategies through the shared development pipeline."""
from qrbase import pipeline


def development_baselines(evaluator):
    return {
        label: evaluator.score_factors(pipeline.factors(baseline=label))
        for label in ("zero", "momentum", "reversal", "ten_factors")
    }
