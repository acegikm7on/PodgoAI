"""P2 factory tone-profile database: pgb parse, policy, vector, store, search, vocabulary.

Offline only: a synthetic .pgb is built here; no USB, audio or real backup.
"""
import json
import zlib
from pathlib import Path

import pytest

from podgoai.analyze.relations import profile_vector as pv
from podgoai.preset import editor, l6helix
from podgoai.record import factory_profiles as fp
from podgoai.record import tone_search, tone_vocabulary
from podgoai.record.tone_profiles import ProfileStore

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_raw():
    return l6helix.parse_blob(l6helix.extract_blob((FIXTURES / "spec02_knob.bin").read_bytes()))


def fixture_body(name="Fixture"):
    return editor.PresetEditor(fixture_raw()).to_pgp(name)["data"]


def write_pgb(path, factory, user=()):
    """AF6L header, then zlib JSON streams the way POD Go Edit lays them out."""
    def setlist(name, presets):
        return {"schema": "L6Setlist", "version": 2,
                "data": {"meta": {"name": name}, "presets": list(presets) + [{}] * (128 - len(presets))}}
    parts = [b"AF6L\x00\x00\x00\x02Factory\x00User\x00",
             zlib.compress(json.dumps({"schema": "L6Globals", "data": {}}).encode()),
             zlib.compress(b"RIFF....WAVEfmt not json"),
             zlib.compress(json.dumps(setlist("Factory", factory)).encode()),
             zlib.compress(json.dumps(setlist("User", user)).encode())]
    path.write_bytes(b"".join(parts))
    return path


# ---- P2.3 pgb parse and configuration policy ---------------------------------

def test_pgb_reader_finds_setlists_and_empty_slots(tmp_path):
    from podgoai.preset.pgb import read_pgb
    path = write_pgb(tmp_path / "b.pgb", [fixture_body("A"), fixture_body("B")])
    setlists = read_pgb(path)
    assert set(setlists) == {"Factory", "User"}
    assert len(setlists["Factory"]) == 128
    assert setlists["Factory"][0]["meta"]["name"] == "A"
    assert setlists["Factory"][2] is None and setlists["User"][0] is None


def test_pgb_reader_rejects_missing_header(tmp_path):
    from podgoai.preset.pgb import read_pgb
    bad = tmp_path / "bad.pgb"
    bad.write_bytes(b"XXXX" + zlib.compress(b"{}"))
    with pytest.raises(ValueError, match="AF6L"):
        read_pgb(bad)


def test_policy_base_effects_eq_and_exclusions():
    profile = fp.preset_profile(fixture_body(), 0)
    assert profile["supported"]
    types = sorted(c["profile_type"] for c in profile["configurations"])
    assert types == ["amp_cab", "effect", "effect", "effect", "eq_setting", "full_chain"]
    effects = {c["category"] for c in profile["configurations"] if c["profile_type"] == "effect"}
    assert effects == {"Dist", "Filter", "Pitch"}
    assert {e["category"] for e in profile["excluded"]} == {"Vol", "Wah", "Send/Return"}
    base = next(v for v in profile["variants"] if v["id"] == "base")
    assert base["enabled"] == {"0": False, "1": False, "2": False, "3": False, "4": False,
                               "5": True, "6": True, "7": False, "8": False}
    for variant in profile["variants"]:
        if variant["kind"] == "effect":
            extra = {k for k, v in variant["enabled"].items() if v and not base["enabled"][k]}
            assert extra == {str(variant["slot"])}
    assert [v["id"] for v in profile["variants"]] == ["base", "fx2", "fx3", "fx8"]
    effect = next(c for c in profile["configurations"] if c["profile_type"] == "effect")
    assert effect["base_config_id"] == profile["amp_cab_config_id"]
    assert effect["chain"]["relative_to_amp"] == "pre"


def test_original_variant_and_counts_summary():
    bodies = [fixture_body("A"), fixture_body("B"), None]
    built = fp.build_configurations(bodies, include_original=True)
    summary = built["summary"]
    assert summary["presets"] == 2 and summary["supported_presets"] == 2
    assert summary["amp_models"] == 1 and summary["cab_models"] == 1 and summary["amp_cab_model_pairs"] == 1
    assert summary["effect_placements"] == 6 and summary["effect_models"] == 3
    assert summary["renders_per_input"] == 10
    assert summary["unique_renders_per_input"] == 5
    assert built["presets"][0]["variants"][-1]["id"] == "original"


def test_unsupported_preset_without_single_amp_and_cab():
    body = fixture_body()
    dsp = body["tone"]["dsp0"]
    cab = next(k for k, b in dsp.items() if isinstance(b, dict) and "Cab" in str(b.get("@model")))
    del dsp[cab]
    profile = fp.preset_profile(body, 3)
    assert not profile["supported"] and "Cab" in profile["reason"]


def test_snapshot_controller_value_overrides_base_parameter():
    body = fixture_body()
    tone = body["tone"]
    key = next(k for k, b in tone["dsp0"].items() if isinstance(b, dict) and b.get("@model") == "HD2_DM4TubeDrive")
    param = next(p for p in tone["dsp0"][key] if not p.startswith("@"))
    snapshot = tone["global"].get("@current_snapshot", 0)
    tone.setdefault("controller", {}).setdefault("dsp0", {}).setdefault(key, {})[param] = {
        "@controller": fp.SNAPSHOT_CONTROLLER, "@min": 0.0, "@max": 1.0}
    tone[f"snapshot{snapshot}"]["@valid"] = True
    tone[f"snapshot{snapshot}"].setdefault("controllers", {}).setdefault("dsp0", {}).setdefault(key, {})[param] = {
        "@value": 0.123}
    block = next(b for b in fp.preset_profile(body, 0)["blocks"] if b["model"] == "HD2_DM4TubeDrive")
    assert block["parameters"][param] == 0.123


# ---- P2.2 vector ---------------------------------------------------------------

def test_vector_counts_and_missing_values_are_none_not_zero():
    assert len(pv.applicable("io")) == 43 and len(pv.applicable("ab")) == 41
    result = {"relation": "input_output",
              "level_change_output_minus_di": {"valid": True, "p50_dbfs": 4.5},
              "segment_output_minus_di": {"valid": False, "sustain_shape_delta_db": {"125_hz": 1.0}},
              "noise": {"delta": {"noise_floor_db": 0.0}}}
    values = pv.extract(result)
    assert values["level_p50_db"] == 4.5
    assert values["band_125_db"] is None and values["low_db"] is None and values["tilt_db_per_oct"] is None
    assert values["noise_floor_db"] == 0.0
    assert values["hiss_db"] is None
    assert set(values) == {f.name for f in pv.applicable("io")}


def test_vector_ab_bands_groups_and_repeat_errors():
    bands = {key: 1.0 + i * 0.5 for i, (key, _label) in enumerate(pv.BANDS)}
    values = pv.extract({"relation": "differential_ab", "high_res": {"valid": True, "octave_10_delta_db": bands}})
    assert values["band_1k_db"] == bands["1000_hz"]
    assert values["mid_db"] == pytest.approx((bands["500_hz"] + bands["1000_hz"]) / 2)
    assert values["tilt_db_per_oct"] == pytest.approx(0.5)
    assert "crest_change_db" not in values
    summary = {"octave_10_abs_db": {"1000_hz": {"pairs": 4, "p90_abs_db": 0.3, "max_abs_db": 0.5},
                                    "125_hz": {"pairs": 1, "p90_abs_db": 0.1, "max_abs_db": 0.2}}}
    errors = pv.repeat_errors(summary)
    assert errors["band_1k_db"] == 0.3 and errors["band_125_db"] == 0.2


# ---- P2.1 / P2.5 store ---------------------------------------------------------

VERSIONS = {"features_version": 2, "profile_vector_version": 1, "measurement_version": 13}


def test_store_dedupes_configurations_and_measurements(tmp_path):
    profiles = fp.build_configurations([fixture_body("A"), fixture_body("B")])["presets"]
    with ProfileStore(tmp_path / "p.sqlite3") as store:
        for profile in profiles:
            for row in profile["configurations"]:
                store.upsert_configuration(row)
        amp_cab = store.configurations("amp_cab")
        assert len(amp_cab) == 1 and len(amp_cab[0]["sources"]) == 2
        config_id = amp_cab[0]["config_id"]
        first = store.insert_measurement(config_id=config_id, reference_id="di", input_id="in1", relation="io",
                                         result={"x": 1}, versions=VERSIONS, input_name="metal")
        again = store.insert_measurement(config_id=config_id, reference_id="di", input_id="in1", relation="io",
                                         result={"x": 2}, versions=VERSIONS, input_name="metal")
        assert first[1] and not again[1] and first[0] == again[0]
        newer = store.insert_measurement(config_id=config_id, reference_id="di", input_id="in1", relation="io",
                                         result={"x": 3}, versions={**VERSIONS, "profile_vector_version": 2})
        assert newer[1] and newer[0] != first[0]
        store.write_features(first[0], {"band_1k_db": 1.5, "hiss_db": None}, pv.units(), {"band_1k_db": 0.2})
        features = store.features_for(first[0])
        assert features["band_1k_db"] == {"value": 1.5, "unit": "dB", "valid": True, "repeat_error": 0.2}
        assert features["hiss_db"]["value"] is None and not features["hiss_db"]["valid"]
        assert (config_id, "in1", "io") in store.existing_keys()
        with pytest.raises(ValueError):
            store.insert_measurement(config_id="amp_cab:missing", reference_id="di", input_id="in1",
                                     relation="io", result={}, versions=VERSIONS)
        assert store.record_feedback({"mode": "base_tone"}, config_id, "a", 4.0) == 1
        with pytest.raises(ValueError):
            store.record_feedback({}, config_id, "maybe")


# ---- P2.6 search -----------------------------------------------------------------

def seeded_store(path):
    """Two presets with different amps: one amp_cab io and one effect ab measurement per input."""
    store = ProfileStore(path)
    rows = []
    for i, amp in enumerate(("AmpA", "AmpB")):
        base = {"config_id": f"amp_cab:{i}", "profile_type": "amp_cab", "source": "factory", "preset_slot": f"0{i+1}A",
                "category": "Amp+Cab", "model": f"{amp}+Cab", "amp_model": amp, "cab_model": "Cab",
                "parameters": {}, "config_hash": f"base{i}"}
        effect = {"config_id": f"effect:{i}", "profile_type": "effect", "source": "factory",
                  "preset_slot": f"0{i+1}A", "category": "Dist", "model": "Drive", "amp_model": amp,
                  "cab_model": "Cab", "parameters": {}, "chain": {"relative_to_amp": "pre"},
                  "config_hash": f"fx{i}", "base_config_id": f"amp_cab:{i}"}
        rows += [store.upsert_configuration(base), store.upsert_configuration(effect)]
    data = {  # config: (input, relation, features)
        "amp_cab:0": {"band_1k_db": 2.0, "level_p50_db": 10.0, "crest_change_db": -3.0},
        "amp_cab:1": {"band_1k_db": 6.0, "level_p50_db": 10.0, "crest_change_db": None},
        "effect:0": {"band_1k_db": 1.0, "level_p50_db": 0.5},
        "effect:1": {"band_1k_db": 3.0, "level_p50_db": 0.0},
    }
    rows = [(c, "ab" if c.startswith("effect") else "io", f) for c, f in data.items()]
    rows.append(("effect:0", "io", {"band_1k_db": 3.5, "level_p50_db": 10.5}))
    for config_id, relation, features in rows:
        for input_id in ("in-metal", "in-latin"):
            mid, _ = store.insert_measurement(config_id=config_id, reference_id="r", input_id=input_id,
                                              relation=relation, result={}, versions=VERSIONS,
                                              input_name=input_id[3:])
            store.write_features(mid, features, pv.units(), {"band_1k_db": 0.25})
    return store


def test_tolerance_distance_math():
    targets = tone_search.normalize_targets({"band_1k_db": {"value": 0.0, "tolerance": 1.0},
                                             "level_p50_db": {"value": 0.0, "tolerance": 0.0, "weight": 3.0}})
    scored = tone_search.score_input({"band_1k_db": (3.0, 0.5), "level_p50_db": (None, None)}, targets)
    assert scored["detail"]["band_1k_db"]["error"] == pytest.approx((3.0 - 1.0) / 2.0)
    assert scored["distance"] == pytest.approx(1.0)
    assert scored["coverage"] == pytest.approx(1 / 4)
    inside = tone_search.score_input({"band_1k_db": (0.8, 0.0), "level_p50_db": (0.0, None)}, targets)
    assert inside["distance"] == 0.0 and inside["coverage"] == 1.0
    noisy = tone_search.score_input({"band_1k_db": (1.5, 2.0), "level_p50_db": (0.0, None)}, targets)
    assert noisy["detail"]["band_1k_db"]["met"] and noisy["detail"]["band_1k_db"]["noise_limited"]
    combined = tone_search.combine([{"distance": 3.0, "coverage": 1.0}, {"distance": 4.0, "coverage": 0.5}])
    assert combined["distance"] == pytest.approx((12.5) ** 0.5)
    assert combined["score"] == pytest.approx(combined["distance"] + tone_search.COVERAGE_PENALTY * 0.25)


def test_search_modes_tiers_coverage_and_estimates(tmp_path):
    with seeded_store(tmp_path / "s.sqlite3") as store:
        result = tone_search.search(store, "base_tone", {"band_1k_db": 2.0, "crest_change_db": -3.0},
                                    context={"config_id": "amp_cab:0", "amp_model": "AmpA", "cab_model": "Cab"})
        first, second = result["candidates"]
        assert first["config_id"] == "amp_cab:0" and first["tier_name"] == "same_chain"
        assert first["distance"] == 0.0 and first["coverage"] == 1.0 and first["confidence"] == "high"
        assert second["tier_name"] == "similar_amp_cab" and second["coverage"] == 0.5
        assert "crest_change_db" in second["missing_features"]
        assert "coverage_below_0.8" in second["downgrades"]
        assert any(u["feature"] == "band_1k_db" for u in second["unmet"])
        assert set(first["inputs"]) == {"metal", "latin"}

        single = tone_search.search(store, "effect_delta", {"band_1k_db": 3.0}, input_ids=["metal"])
        assert single["candidates"][0]["config_id"] == "effect:1"
        assert "single_input" in single["candidates"][0]["downgrades"]
        assert single["candidates"][0]["tier_name"] == "different_amp_cab"

        with pytest.raises(ValueError, match="not measured"):
            tone_search.search(store, "effect_delta", {"crest_change_db": 0.0})

        full = tone_search.search(store, "full_chain", {"band_1k_db": 9.0})
        estimate = full["candidates"][0]
        assert estimate["needs_measurement"] and estimate["tier_name"] == "estimated"
        assert estimate["config_id"] == "effect:1" and estimate["distance"] == 0.0
        assert estimate["confidence"] == "low"
        assert full["considered"] == 2

        combo = tone_search.search(store, "full_chain", {"band_1k_db": 3.5}, category="Dist")["candidates"][0]
        assert combo["config_id"] == "effect:0" and combo["measured_as"] == "amp_cab+effect vs DI"
        assert not combo["needs_measurement"] and combo["distance"] == 0.0


def test_coverage_counts_requested_inputs_that_were_not_measured(tmp_path):
    with ProfileStore(tmp_path / "c.sqlite3") as store:
        for name, measured in (("A", {"in-metal": 2.0}), ("B", {"in-metal": 2.6, "in-latin": 2.6})):
            config_id = store.upsert_configuration({"config_id": f"effect:{name}", "profile_type": "effect",
                                                    "source": "test", "category": "Dist", "model": name,
                                                    "config_hash": name})
            for input_id, value in measured.items():
                mid, _ = store.insert_measurement(config_id=config_id, reference_id="r", input_id=input_id,
                                                  relation="ab", result={}, versions=VERSIONS,
                                                  input_name=input_id[3:])
                store.write_features(mid, {"mid_db": value}, pv.units())
        for inputs in (None, ["metal", "latin"]):
            ranked = tone_search.search(store, "effect_delta", {"mid_db": 2.0}, input_ids=inputs)["candidates"]
            assert [c["model"] for c in ranked] == ["B", "A"]
            b, a = ranked
            assert b["coverage"] == 1.0 and b["score"] == pytest.approx(0.05)
            assert a["coverage"] == 0.5 and a["score"] == pytest.approx(0.5)
            assert a["missing_inputs"] == ["latin"] and b["missing_inputs"] == []


def effect_store(path, effects):
    """effects: {model: {feature: value}} as effect ab on metal and latin."""
    store = ProfileStore(path)
    for name, features in effects.items():
        config_id = store.upsert_configuration({"config_id": f"effect:{name}", "profile_type": "effect",
                                                "source": "test", "category": "Reverb", "model": name,
                                                "config_hash": name})
        for input_id in ("in-metal", "in-latin"):
            mid, _ = store.insert_measurement(config_id=config_id, reference_id="r", input_id=input_id,
                                              relation="ab", result={}, versions=VERSIONS,
                                              input_name=input_id[3:])
            store.write_features(mid, features, pv.units())
    return store


def test_directional_targets_only_penalize_the_wrong_side():
    targets = tone_search.normalize_targets({
        "tail_energy_db": {"value": 6.0, "tolerance": 1.0, "direction": "at_least"},
        "band_1k_db": {"value": -2.0, "tolerance": 0.5, "direction": "at_most"}})
    over = tone_search.score_input({"tail_energy_db": (14.0, None), "band_1k_db": (-6.0, None)}, targets)
    assert over["distance"] == 0.0 and all(d["met"] for d in over["detail"].values())
    short = tone_search.score_input({"tail_energy_db": (3.0, None), "band_1k_db": (0.0, None)}, targets)
    assert short["detail"]["tail_energy_db"]["error"] == pytest.approx(
        2.0 / pv.BY_NAME["tail_energy_db"].scale, abs=1e-4)
    assert short["detail"]["band_1k_db"]["error"] == pytest.approx(1.5 / pv.BY_NAME["band_1k_db"].scale, abs=1e-4)
    assert not any(d["met"] for d in short["detail"].values())
    with pytest.raises(ValueError, match="direction"):
        tone_search.normalize_targets({"band_1k_db": {"value": 0.0, "direction": "more"}})


def test_space_word_prefers_the_large_tail_over_a_near_miss(tmp_path):
    with effect_store(tmp_path / "e.sqlite3", {
            "Plate": {"tail_energy_db": 14.0, "tail_decay_ms": 860.0, "overshoot_db": 0.1},
            "Room": {"tail_energy_db": 3.0, "tail_decay_ms": 200.0, "overshoot_db": 2.2}}) as store:
        result = tone_search.request(store, "effect_delta", words=["공간감"], targets={"overshoot_db": 0.0})
        assert result["targets"]["tail_energy_db"]["direction"] == "at_least"
        assert result["targets"]["overshoot_db"]["direction"] == "exact"
        plate, room = result["candidates"]
        assert plate["model"] == "Plate" and plate["distance"] == 0.0 and plate["targets_met_fraction"] == 1.0
        assert room["targets_met_fraction"] == 0.0 and room["confidence"] == "low"
        assert "no_target_met" in room["downgrades"]
        assert result["best_targets_met_fraction"] == 1.0 and result["match"].startswith("at least one")


def test_unmet_main_targets_lower_confidence_and_report_no_match(tmp_path):
    with effect_store(tmp_path / "e.sqlite3", {
            "Squeeze": {"sustain_minus_attack_db": 0.4, "sustain_ms": 20.0, "overshoot_db": 0.0},
            "Chorus": {"sustain_minus_attack_db": 0.0, "sustain_ms": 0.0, "overshoot_db": 0.0}}) as store:
        result = tone_search.request(store, "effect_delta", words=["서스테인"], targets={"overshoot_db": 0.0})
        assert result["primary_targets"] == ["sustain_minus_attack_db", "sustain_ms"]
        assert result["best_targets_met_fraction"] == 0.0
        assert result["match"].startswith("no candidate")
        for candidate in result["candidates"]:
            assert candidate["confidence"] == "low" and candidate["targets_met_fraction"] == 0.0
            assert "no_target_met" in candidate["downgrades"]
            assert {u["feature"] for u in candidate["unmet"]} >= {"sustain_minus_attack_db"}
            assert any(r["feature"] == "overshoot_db" for r in candidate["reasons"])
    level, downgrades = tone_search.confidence(1, 1.0, 2, False, 0.0)
    assert level == "low" and downgrades == ["no_target_met"]
    assert tone_search.confidence(1, 1.0, 2, False, 0.6) == ("high", [])


def test_search_request_words_use_reference_and_explicit_override(tmp_path):
    with seeded_store(tmp_path / "s.sqlite3") as store:
        result = tone_search.request(store, "base_tone", words=["mids"], context_config_id="amp_cab:0",
                                     targets={"level_p50_db": 10.0})
        assert result["ok"]
        vocabulary = result["vocabulary"]
        assert vocabulary["status"] == "hypothesis" and vocabulary["reference_source"] == "amp_cab:0"
        assert result["targets"]["band_1k_db"]["value"] == pytest.approx(2.0 + 1.5)
        assert result["targets"]["band_1k_db"]["weight"] == 1.0
        assert result["targets"]["level_p50_db"]["value"] == 10.0
        assert "mid_db" in vocabulary["no_reference"]
        empty = tone_search.request(store, "base_tone", words=["unknownword"])
        assert not empty["ok"] and empty["vocabulary"]["unknown"] == ["unknownword"]


def test_vocabulary_negation_and_mode_filter():
    result = tone_vocabulary.interpret(["밝은", "less bright", "compressed"], "effect_delta")
    assert result["targets"]["high_db"]["value"] == 0.0
    assert result["targets"]["io_slope"]["value"] == -0.3
    assert result["unsupported_for_mode"] == ["crest_change_db"]
    assert all(m["status"] == "hypothesis" for m in result["matched"])
    no_ref = tone_vocabulary.interpret(["bright"], "base_tone")
    assert no_ref["targets"] == {} and "high_db" in no_ref["no_reference"]
    for _word, (_aliases, changes, weights) in tone_vocabulary.WORDS.items():
        assert set(changes) | set(weights) <= set(pv.BY_NAME)
