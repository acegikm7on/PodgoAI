"""Tone words -> profile-feature targets (P2.7); an initial hypothesis table, not a judgment.

Each word maps to signed feature changes with weights. Every entry is a
hypothesis to confirm with the user before searching: the table says which
measured direction a word is assumed to mean, never whether a tone is good.

For base_tone and full_chain the change is added to a reference (a context
configuration's measured features, or the population median of the pool);
for effect_delta the change itself is the target, because effect features are
already ON-minus-OFF differences. A word sets a direction, so its target is
one-sided: at least the listed change upward, at most the listed change downward.
"""
from __future__ import annotations

from podgoai.analyze.relations import profile_vector as pv

VOCABULARY_VERSION = 1
STATUS = "hypothesis"
NEGATIONS = ("less ", "not ", "덜 ", "안 ")

# word: (aliases, {feature: change}, {feature: weight}); missing weight = 1.0
WORDS: dict[str, tuple[tuple[str, ...], dict[str, float], dict[str, float]]] = {
    "bright": (("밝은", "밝게", "쨍한", "brighter"), {"high_mid_db": 2.0, "high_db": 2.0, "tilt_db_per_oct": 0.5}, {}),
    "dark": (("어두운", "어둡게", "darker"), {"high_mid_db": -1.5, "high_db": -2.0, "tilt_db_per_oct": -0.5}, {}),
    "warm": (("따뜻한", "따뜻하게", "warmer"), {"low_db": 1.5, "high_db": -1.5}, {}),
    "thin": (("얇은", "가는", "thinner"), {"low_db": -2.0, "band_125_db": -2.0}, {}),
    "thick": (("두꺼운", "굵은", "풍성한", "fat", "full"), {"low_db": 2.0, "mid_db": 1.0}, {}),
    "scooped": (("스쿱", "미드 빠진", "scoop"), {"mid_db": -3.0}, {"mid_db": 2.0}),
    "mid_forward": (("미드가 강한", "중음 강조", "mids", "midrange"), {"mid_db": 2.0, "band_1k_db": 1.5}, {"mid_db": 2.0}),
    "boomy": (("붕붕", "웅웅", "부밍"), {"band_125_db": 3.0, "band_62_db": 2.0}, {}),
    "muddy": (("먹먹한", "탁한", "뭉친"), {"band_250_db": 2.5, "band_500_db": 1.0}, {}),
    "harsh": (("거친", "쏘는", "날카로운", "piercing"), {"high_mid_db": 2.5, "band_4k_db": 2.0}, {}),
    "smooth": (("부드러운", "매끄러운", "smoother"), {"high_mid_db": -1.5, "flux_db": -0.3}, {}),
    "compressed": (("압축된", "눌린", "컴프"), {"io_slope": -0.3, "dynamic_range_db": -3.0, "crest_change_db": -2.0}, {}),
    "dynamic": (("다이내믹", "다이나믹", "터치감"), {"io_slope": 0.2, "dynamic_range_db": 2.0}, {}),
    "sustain": (("서스테인", "길게 끄는", "sustaining"), {"sustain_minus_attack_db": 3.0, "sustain_ms": 200.0}, {}),
    "punchy": (("펀치", "펀치감", "단단한"), {"overshoot_db": 2.0, "rise_ms": -5.0}, {}),
    "spacious": (("공간감", "울림", "ambient", "wet"), {"tail_energy_db": 6.0, "tail_decay_ms": 300.0}, {}),
    "dry": (("건조한", "드라이"), {"tail_energy_db": -6.0, "tail_decay_ms": -200.0}, {}),
    "saturated": (("찌그러진", "드라이브감", "게인감", "gainy", "distorted"),
                  {"crest_change_db": -3.0, "high_order_db": 3.0, "even_odd_db": 1.0}, {}),
    "clean": (("깨끗한", "클린"), {"high_order_db": -3.0, "inharmonic_db": -3.0}, {}),
    "quiet_noise": (("잡음 적은", "조용한", "low noise"), {"noise_floor_db": -6.0, "hiss_db": -6.0}, {}),
    "loud": (("크게", "볼륨 큰", "louder"), {"level_p50_db": 3.0}, {}),
    "soft": (("작게", "볼륨 작은", "quieter"), {"level_p50_db": -3.0}, {}),
}


def _index() -> dict[str, str]:
    index = {}
    for word, (aliases, _changes, _weights) in WORDS.items():
        for name in (word, word.replace("_", " "), *aliases):
            index[name.lower()] = word
    return index


INDEX = _index()


def lookup(text: str) -> tuple[str | None, float]:
    """(table word, sign) for one phrase; a leading 'less'/'덜' flips the direction."""
    raw = " ".join(str(text).strip().lower().split())
    sign = 1.0
    for prefix in NEGATIONS:
        if raw.startswith(prefix):
            raw, sign = raw[len(prefix):].strip(), -1.0
            break
    return INDEX.get(raw), sign


def interpret(words: list[str], mode: str, reference: dict[str, float] | None = None) -> dict:
    """Feature targets for the search; every mapping is returned for the user to confirm."""
    relation = "ab" if mode == "effect_delta" else "io"
    changes: dict[str, float] = {}
    weights: dict[str, float] = {}
    matched, unknown, unsupported, unreferenced = [], [], [], []
    for text in words or []:
        word, sign = lookup(text)
        if word is None:
            unknown.append(text)
            continue
        _aliases, delta, weight = WORDS[word]
        matched.append({"text": text, "word": word, "direction": "inverse" if sign < 0 else "as_listed",
                        "changes": {k: sign * v for k, v in delta.items()}, "status": STATUS})
        for name, value in delta.items():
            if pv.BY_NAME[name].source(relation) is None:
                unsupported.append(name)
                continue
            changes[name] = changes.get(name, 0.0) + sign * value
            weights[name] = max(weights.get(name, 0.0), weight.get(name, 1.0))
    targets = {}
    for name, change in changes.items():
        if relation == "ab":
            base = 0.0
        elif reference and reference.get(name) is not None:
            base = float(reference[name])
        else:
            unreferenced.append(name)
            continue
        targets[name] = {"value": round(base + change, 4), "weight": weights[name],
                         "direction": "at_least" if change > 0 else "at_most" if change < 0 else "exact"}
    return {"targets": targets, "matched": matched, "unknown": unknown,
            "unsupported_for_mode": sorted(set(unsupported)), "no_reference": sorted(unreferenced),
            "reference": "change itself (effect delta)" if relation == "ab" else
            ("supplied" if reference else "none"),
            "status": STATUS, "vocabulary_version": VOCABULARY_VERSION,
            "note": "assumed word meanings; confirm with the user before relying on them"}


def table() -> list[dict]:
    return [{"word": w, "aliases": list(a), "changes": c, "weights": wt, "status": STATUS}
            for w, (a, c, wt) in WORDS.items()]
