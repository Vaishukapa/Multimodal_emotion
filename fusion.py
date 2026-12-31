"""Late fusion of model scores on a shared valence scale."""

from dataclasses import dataclass
from math import isfinite, log

LABELS = ("positive", "neutral", "negative")
WEIGHTS = {"face": 0.4, "voice": 0.4, "text": 0.2}
UNCERTAINTY_LIMIT = 0.55
MINIMUM_LEAD = 0.15
LABEL_MAPS = {
    "face": {
        "happy": "positive", "neutral": "neutral", "angry": "negative",
        "disgust": "negative", "fear": "negative", "sad": "negative",
    },
    "voice": {"hap": "positive", "neu": "neutral", "ang": "negative", "sad": "negative"},
    "text": {"positive": "positive", "negative": "negative"},
}


@dataclass(frozen=True)
class FusionResult:
    label: str
    scores: dict[str, float]
    uncertainty: float
    contributions: dict[str, float]
    reasons: tuple[str, ...] = ()


def fuse(signals: dict[str, dict[str, float]]) -> FusionResult:
    features = []
    for source, weight in WEIGHTS.items():
        raw = signals.get(source, {})
        total = sum(raw.values())
        if not total or any(not isfinite(score) or score < 0 for score in raw.values()):
            continue
        mapped = dict.fromkeys(LABELS, 0.0)
        for label, score in raw.items():
            target = LABEL_MAPS[source].get(label)
            if target:
                mapped[target] += score / total
        usable_mass = sum(mapped.values())
        if usable_mass >= 0.25:
            distribution = {label: score / usable_mass for label, score in mapped.items()}
            features.append((source, weight * usable_mass, distribution))

    coverage = sum(weight for _, weight, _ in features)
    if not features:
        return FusionResult("insufficient signal", {}, 1.0, {})

    contributions = {source: weight / coverage for source, weight, _ in features}
    scores = {
        label: sum(contributions[source] * dist[label] for source, _, dist in features)
        for label in LABELS
    }
    entropy = -sum(score * log(score) for score in scores.values() if score > 0) / log(len(LABELS))
    disagreement = sum(
        contributions[source] * sum(abs(dist[label] - scores[label]) for label in LABELS) / 2
        for source, _, dist in features
    )
    factors = (
        (0.55 * entropy, "The combined scores are spread across several possible results."),
        (0.30 * disagreement, "The available signals disagree with each other."),
        (0.15 * (1 - coverage), "Some signals are missing or hard to map to a combined result."),
    )
    uncertainty = min(1.0, max(0.0, sum(value for value, _ in factors)))
    ranked = sorted(scores, key=scores.get, reverse=True)
    margin = scores[ranked[0]] - scores[ranked[1]]
    reasons = []
    if margin < MINIMUM_LEAD:
        first, second = ranked[:2]
        reasons.append(
            f"The top results are close. {first.capitalize()} scored {scores[first]:.1%} "
            f"and {second} scored {scores[second]:.1%}. The app needs a lead of at least "
            f"{MINIMUM_LEAD * 100:.0f} percentage points."
        )
    if uncertainty >= UNCERTAINTY_LIMIT:
        _, explanation = max(factors, key=lambda factor: factor[0])
        reasons.append(f"Uncertainty reached the {UNCERTAINTY_LIMIT:.0%} cutoff. {explanation}")
    label = "uncertain" if reasons else ranked[0]
    return FusionResult(label, scores, uncertainty, contributions, tuple(reasons))
