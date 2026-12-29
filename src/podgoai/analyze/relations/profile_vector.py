"""Searchable tone-profile vector (P2.2) taken from analyze_io / analyze_ab results.

Each feature names its unit, the relations it applies to, where its value
comes from in each relation's result, a scale s and a default tolerance
epsilon for the tolerance distance e = max(0, |x - t| - epsilon) / s.
io values describe the output relative to its DI; ab values are ON minus OFF
(B minus A). A value is None whenever its section is invalid or absent; it is
never filled with zero. additive marks dB-type changes that may be summed
along a chain for an estimate (never a measurement).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

PROFILE_VECTOR_VERSION = 1

BANDS = (("31p25_hz", "31"), ("62p5_hz", "62"), ("125_hz", "125"), ("250_hz", "250"), ("500_hz", "500"),
         ("1000_hz", "1k"), ("2000_hz", "2k"), ("4000_hz", "4k"), ("8000_hz", "8k"), ("16000_hz", "16k"))
BAND_HZ = {key: float(key.split("_")[0].replace("p", ".")) for key, _ in BANDS}
GROUPS = {"low": ("125_hz", "250_hz"), "mid": ("500_hz", "1000_hz"),
          "high_mid": ("2000_hz", "4000_hz"), "high": ("8000_hz", "16000_hz")}
TILT_BANDS = ("250_hz", "500_hz", "1000_hz", "2000_hz", "4000_hz")
RELATION_NAMES = {"input_output": "io", "differential_ab": "ab"}

Source = str | Callable[[dict], float | None] | None


@dataclass(frozen=True)
class Feature:
    name: str
    unit: str
    group: str
    scale: float
    tolerance: float
    io: Source
    ab: Source
    additive: bool = False
    description: str = ""

    def source(self, relation: str) -> Source:
        return self.io if relation == "io" else self.ab if relation == "ab" else None


def _number(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def lookup(result: dict, path: str) -> float | None:
    """Dotted path into a result; None when any section on the way is invalid or missing."""
    node = result
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        if node.get("valid") is False:
            return None
        node = node.get(part)
    return _number(node)


def _section(result: dict, path: str) -> dict | None:
    node = result
    for part in path.split("."):
        if not isinstance(node, dict) or node.get("valid") is False:
            return None
        node = node.get(part)
    return node if isinstance(node, dict) and node.get("valid") is not False else None


def _band_source(relation: str, key: str) -> str:
    return (f"segment_output_minus_di.sustain_shape_delta_db.{key}" if relation == "io"
            else f"high_res.octave_10_delta_db.{key}")


def _bands(result: dict, relation: str) -> dict[str, float | None]:
    return {key: lookup(result, _band_source(relation, key)) for key, _ in BANDS}


def _group(name: str, relation: str) -> Callable[[dict], float | None]:
    def value(result):
        bands = _bands(result, relation)
        parts = [bands[k] for k in GROUPS[name]]
        return None if any(v is None for v in parts) else sum(parts) / len(parts)
    return value


def _tilt(relation: str) -> Callable[[dict], float | None]:
    def value(result):
        bands = _bands(result, relation)
        points = [(math.log2(BAND_HZ[k]), bands[k]) for k in TILT_BANDS if bands[k] is not None]
        if len(points) < 4:
            return None
        mean_x = sum(x for x, _ in points) / len(points)
        mean_y = sum(y for _, y in points) / len(points)
        denominator = sum((x - mean_x) ** 2 for x, _ in points)
        return sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator
    return value


def _difference(path_a: str, path_b: str) -> Callable[[dict], float | None]:
    def value(result):
        a, b = lookup(result, path_a), lookup(result, path_b)
        return None if a is None or b is None else b - a
    return value


def _octaves(path_a: str, path_b: str) -> Callable[[dict], float | None]:
    def value(result):
        a, b = lookup(result, path_a), lookup(result, path_b)
        return None if a is None or b is None or a <= 0 or b <= 0 else math.log2(b / a)
    return value


def _contrast_mean(result: dict) -> float | None:
    delta = _section(result, "descriptors.delta")
    values = (delta or {}).get("contrast_db")
    if not isinstance(values, dict) or not values:
        return None
    numbers = [_number(v) for v in values.values()]
    return None if any(v is None for v in numbers) else sum(numbers) / len(numbers)


def _fixed_resonances(section: dict | None) -> list[dict] | None:
    if not isinstance(section, dict) or not section.get("valid"):
        return None
    return [p for p in section.get("peaks") or [] if p.get("fixed_resonance_candidate")]


def _resonance(kind: str, relation: str) -> Callable[[dict], float | None]:
    def measure(peaks):
        if kind == "count":
            return float(len(peaks))
        return max((float(p["excess_db"]) for p in peaks), default=0.0)

    def value(result):
        if relation == "io":
            peaks = _fixed_resonances((result.get("output") or {}).get("resonance_peaks"))
            return None if peaks is None else measure(peaks)
        sides = result.get("resonance_peaks") or {}
        a, b = _fixed_resonances(sides.get("a")), _fixed_resonances(sides.get("b"))
        return None if a is None or b is None else measure(b) - measure(a)
    return value


def _features() -> tuple[Feature, ...]:
    rows: list[Feature] = [
        Feature("level_p50_db", "dB", "level", 3.0, 0.5, "level_change_output_minus_di.p50_dbfs",
                "level_distribution.b_minus_a.p50_dbfs", True, "median 10 ms level change on shared active windows"),
        Feature("dynamic_range_db", "dB", "level", 2.0, 0.5, "level_change_output_minus_di.dynamic_range_db",
                "level_distribution.b_minus_a.dynamic_range_db", True, "P90 - P10 change"),
        Feature("attack_level_db", "dB", "level", 3.0, 0.5, "segment_output_minus_di.attack_level_db",
                "segment.attack_level_db", True, "50 ms attack level change (median per note)"),
        Feature("sustain_level_db", "dB", "level", 3.0, 0.5, "segment_output_minus_di.sustain_level_db",
                "segment.sustain_level_db", True, "sustain level change (median per note)"),
        Feature("sustain_minus_attack_db", "dB", "level", 2.0, 0.5,
                _difference("segment_output_minus_di.attack_level_db", "segment_output_minus_di.sustain_level_db"),
                _difference("segment.attack_level_db", "segment.sustain_level_db"), True,
                "sustain change minus attack change; positive = sustain raised relative to attack"),
        Feature("crest_change_db", "dB", "level", 2.0, 0.5,
                _difference("di.levels.crest_db", "output.levels.crest_db"), None, False,
                "whole-file crest factor of output minus DI"),
    ]
    for key, label in BANDS:
        rows.append(Feature(f"band_{label}_db", "dB", "spectrum", 2.0, 0.5,
                            _band_source("io", key), _band_source("ab", key), True,
                            f"level-matched octave band at {BAND_HZ[key]:g} Hz"))
    for name in GROUPS:
        rows.append(Feature(f"{name}_db", "dB", "spectrum", 2.0, 0.5, _group(name, "io"), _group(name, "ab"), True,
                            "mean of " + " and ".join(GROUPS[name])))
    rows += [
        Feature("tilt_db_per_oct", "dB/oct", "spectrum", 1.0, 0.25, _tilt("io"), _tilt("ab"), True,
                "least-squares slope of the 250 Hz - 4 kHz band changes"),
        Feature("centroid_shift_oct", "oct", "spectrum", 0.5, 0.1,
                _octaves("di.segment_spectra.sustain.centroid_hz", "output.segment_spectra.sustain.centroid_hz"),
                None, False, "sustain spectral centroid of output over DI"),
        Feature("rolloff_shift_oct", "oct", "spectrum", 0.5, 0.1,
                _octaves("descriptors.di.rolloff_hz", "descriptors.output.rolloff_hz"),
                _octaves("descriptors.a.rolloff_hz", "descriptors.b.rolloff_hz"), False, "85 % rolloff ratio"),
        Feature("bandwidth_change_hz", "Hz", "spectrum", 300.0, 50.0, "descriptors.delta.bandwidth_hz",
                "descriptors.delta.bandwidth_hz", False, "spectral bandwidth change"),
        Feature("resonance_max_excess_db", "dB", "resonance", 3.0, 1.0, _resonance("max", "io"),
                _resonance("max", "ab"), False, "largest fixed-resonance candidate excess (0 when none found)"),
        Feature("resonance_count", "count", "resonance", 2.0, 0.5, _resonance("count", "io"),
                _resonance("count", "ab"), False, "fixed-resonance candidates"),
        Feature("overshoot_db", "dB", "envelope", 3.0, 1.0, "envelope.delta.overshoot_db",
                "envelope.delta.overshoot_db", False, "attack peak over sustain, change"),
        Feature("rise_ms", "ms", "envelope", 20.0, 5.0, "envelope.delta.rise_ms", "envelope.delta.rise_ms", False,
                "attack rise time change"),
        Feature("decay_db_per_s", "dB/s", "envelope", 20.0, 5.0, "envelope.delta.decay_db_per_s",
                "envelope.delta.decay_db_per_s", False, "sustain decay rate change"),
        Feature("sustain_ms", "ms", "envelope", 100.0, 20.0, "envelope.delta.sustain_ms",
                "envelope.delta.sustain_ms", False, "sustain duration change"),
        Feature("io_slope", "dB/dB", "dynamics", 0.3, 0.05, "strength_response.delta.sustain.slope",
                "strength_response.delta.sustain.slope", False,
                "change of the per-note sustain output-vs-DI slope across picking strength"),
        Feature("even_odd_db", "dB", "harmonics", 3.0, 1.0, "harmonics.delta.even_odd_db",
                "harmonics.delta.even_odd_db", False, "even over odd harmonic energy, change"),
        Feature("high_order_db", "dB", "harmonics", 3.0, 1.0, "harmonics.delta.high_order_db",
                "harmonics.delta.high_order_db", False, "H6-H12 over H2-H5, change"),
        Feature("harmonic_centroid", "harmonic", "harmonics", 0.5, 0.1, "harmonics.delta.harmonic_centroid",
                "harmonics.delta.harmonic_centroid", False, "harmonic-number centroid change"),
        Feature("inharmonic_db", "dB", "harmonics", 3.0, 1.0, "harmonics.delta.inharmonic_residual_db",
                "harmonics.delta.inharmonic_residual_db", False, "inharmonic residual change"),
        Feature("flatness_db", "dB", "descriptors", 3.0, 1.0, "descriptors.delta.flatness_db",
                "descriptors.delta.flatness_db", False, "spectral flatness change"),
        Feature("contrast_db", "dB", "descriptors", 3.0, 1.0, _contrast_mean, _contrast_mean, False,
                "mean spectral contrast change over seven bands"),
        Feature("flux_db", "dB", "descriptors", 1.0, 0.25, "descriptors.delta.flux_db", "descriptors.delta.flux_db",
                False, "spectral flux change"),
        Feature("tail_energy_db", "dB", "time", 6.0, 1.5, "separation.delta.tail_energy_db",
                "separation.delta.tail_energy_db", False, "energy after the DI ends, change"),
        Feature("tail_decay_ms", "ms", "time", 200.0, 50.0, "separation.delta.tail_decay_to_floor_ms",
                "separation.delta.tail_decay_to_floor_ms", False, "tail decay-to-floor time change"),
        Feature("separation_db", "dB", "time", 6.0, 1.5, "separation.delta.inter_note_residual_db",
                "separation.delta.inter_note_residual_db", False, "inter-note residual change"),
        Feature("noise_floor_db", "dB", "noise", 6.0, 2.0, "noise.delta.noise_floor_db", "noise.delta.noise_floor_db",
                False, "noise floor change on quiet windows"),
        Feature("hiss_db", "dB", "noise", 6.0, 2.0, "noise.delta.hiss_db", "noise.delta.hiss_db", False,
                "hiss band change on quiet windows"),
    ]
    names = [f.name for f in rows]
    assert len(names) == len(set(names))
    return tuple(rows)


FEATURES: tuple[Feature, ...] = _features()
BY_NAME: dict[str, Feature] = {f.name: f for f in FEATURES}

#: Feature -> (repeat_noise.summary section, key) giving its observed A/A difference.
REPEAT_KEYS: dict[str, tuple[str, str]] = {
    **{f"band_{label}_db": ("octave_10_abs_db", key) for key, label in BANDS},
    "attack_level_db": ("segment_abs_db", "attack_level_db"),
    "sustain_level_db": ("segment_abs_db", "sustain_level_db"),
}


def relation_of(result: dict) -> str:
    relation = RELATION_NAMES.get(result.get("relation"), result.get("relation"))
    if relation not in ("io", "ab"):
        raise ValueError(f"profile vectors come from io or ab results, not {result.get('relation')}")
    return relation


def applicable(relation: str) -> tuple[Feature, ...]:
    return tuple(f for f in FEATURES if f.source(relation) is not None)


def extract(result: dict, relation: str | None = None) -> dict[str, float | None]:
    """Every feature of the relation; None when its section is invalid or missing."""
    relation = relation or relation_of(result)
    values = {}
    for feature in applicable(relation):
        source = feature.source(relation)
        value = lookup(result, source) if isinstance(source, str) else _number(source(result))
        values[feature.name] = None if value is None else round(value, 4)
    return values


def units() -> dict[str, str]:
    return {f.name: f.unit for f in FEATURES}


def repeat_errors(summary: dict, min_pairs: int = 3) -> dict[str, float]:
    """Observed |A/A| per feature: P90 with at least min_pairs pairs, else the maximum."""
    errors = {}
    for name, (section, key) in REPEAT_KEYS.items():
        stats = (summary.get(section) or {}).get(key) or {}
        pairs = stats.get("pairs") or 0
        value = stats.get("p90_abs_db") if pairs >= min_pairs else stats.get("max_abs_db")
        if pairs and _number(value) is not None:
            errors[name] = float(value)
    return errors


def describe() -> list[dict]:
    """Feature table for tools and documentation."""
    return [{"name": f.name, "unit": f.unit, "group": f.group, "scale": f.scale, "tolerance": f.tolerance,
             "relations": [r for r in ("io", "ab") if f.source(r) is not None], "additive": f.additive,
             "description": f.description} for f in FEATURES]
