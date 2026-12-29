"""Tests for perceptual loudness, dynamic-region, and loudness-matched per-band tone evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from podgoai.analyze import compare_same_di
from podgoai.analyze.perceptual import (
    DEFAULT_LEVEL_MATCH_TARGET_DB,
    active_mask_with_attack_tail,
    is_significant_improvement,
    perceptual_report,
)
from podgoai.record.optimize import TARGET_DB
from podgoai.record.trials import TARGET_ACTIVE_RMS_DB


def test_default_level_match_target_is_zero_db():
    assert DEFAULT_LEVEL_MATCH_TARGET_DB == 0.0
    assert TARGET_DB == 0.0
    assert TARGET_ACTIVE_RMS_DB == 0.0


def test_active_mask_preserves_attack_and_tail():
    levels = np.array([0.0, 0.0, 0.001, 1.0, 0.8, 0.002, 0.0, 0.0, 0.0, 0.0])
    mask = active_mask_with_attack_tail(levels, floor_db=20.0, pad_before=1, pad_after=2)
    # Index 3, 4 are above floor; pad_before=1 keeps index 2 (attack), pad_after=2 keeps 5, 6 (tail)
    assert list(mask) == [False, False, True, True, True, True, True, False, False, False]


def test_perceptual_report_loudness_matched_tone_and_dynamic_regions():
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # Envelope with soft, medium, loud sections
    env = np.concatenate([
        np.full(sr // 3, 0.05),
        np.full(sr // 3, 0.25),
        np.full(sr - 2 * (sr // 3), 0.70),
    ])
    di = env * (0.5 * np.sin(2 * np.pi * 220.0 * t) + 0.3 * np.sin(2 * np.pi * 3000.0 * t))
    tone_a = di.copy()
    # Pure +6 dB gain on B: RMS/perceptual loudness differ by ~+6 dB, but loudness-matched tone loss ~0 dB
    tone_b = di * (10.0 ** (6.0 / 20.0))

    rep = perceptual_report(tone_a, tone_b, di, sr, attack_b_minus_a_db=0.0)
    assert rep["valid"] is True
    assert rep["level_match_target_db"] == 0.0

    ld = rep["loudness_and_dynamics"]
    assert ld["rms_diff_db"] == pytest.approx(6.0, abs=0.1)
    assert ld["perceptual_loudness_diff_db"] == pytest.approx(6.0, abs=0.2)
    assert ld["peak_diff_db"] == pytest.approx(6.0, abs=0.1)
    assert ld["attack_diff_db"] == 0.0
    assert ld["compression_diff_db"] == pytest.approx(0.0, abs=0.1)

    lmt = rep["level_matched_tone"]
    assert lmt["mean_abs_loss_db"] == pytest.approx(0.0, abs=0.15)
    assert lmt["low_mid_weight_loss_db"] == pytest.approx(0.0, abs=0.15)
    assert lmt["clarity_loss_db"] == pytest.approx(0.0, abs=0.15)
    assert "250Hz" in lmt["per_band_loss_db"]
    assert "4kHz" in lmt["per_band_loss_db"]

    for region in ("soft", "medium", "loud"):
        assert rep["dynamic_regions"][region]["frames"] > 0
        assert rep["dynamic_regions"][region]["rms_diff_db"] == pytest.approx(6.0, abs=0.2)


def test_perceptual_report_detects_low_mid_and_clarity_loss():
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # Signal with strong 250 Hz (low-mid) and 4 kHz (clarity)
    di = 0.3 * np.sin(2 * np.pi * 250.0 * t) + 0.3 * np.sin(2 * np.pi * 4000.0 * t) + 0.3 * np.sin(2 * np.pi * 1000.0 * t)
    tone_a = di.copy()
    # Attenuate 250 Hz (low-mid weight loss) in B
    tone_b = 0.05 * np.sin(2 * np.pi * 250.0 * t) + 0.3 * np.sin(2 * np.pi * 4000.0 * t) + 0.3 * np.sin(2 * np.pi * 1000.0 * t)

    rep = perceptual_report(tone_a, tone_b, di, sr)
    lmt = rep["level_matched_tone"]
    assert lmt["per_band_loss_db"]["250Hz"] < -5.0
    assert lmt["low_mid_weight_loss_db"] < -2.0


def test_repeat_error_margin_rejects_insignificant_improvement():
    assert is_significant_improvement(0.18, 0.20, repeat_error_margin=0.05) is False
    assert is_significant_improvement(0.10, 0.20, repeat_error_margin=0.05) is True


def test_compare_same_di_includes_perceptual_section():
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    di = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    res = compare_same_di(di, di, di, sr)
    assert "perceptual" in res["tone_b_minus_a"]
    assert res["tone_b_minus_a"]["perceptual"]["valid"] is True


def test_request_key_ignores_job_name_date_and_memo():
    from podgoai.record.measurement_cache import request_key

    base = {"tc": "tc1", "takes": ["t1"], "fixed_gain": 0.2}
    with_meta = {**base, "job_name": "run-1", "date": "2026-11-17", "memo": "evening test", "title": "808"}
    assert request_key(base) == request_key(with_meta)


def test_performance_summarize_reports_reuse_new_device_and_elapsed():
    from podgoai.record.performance import summarize

    totals = summarize([
        {
            "elapsed_s": 12.5,
            "playback_capture_s": 4.0,
            "non_playback_s": 8.5,
            "analysis_playback_overlap_s": 0.0,
            "counters": {"trial_cache_hits": 3, "new_b_renders": 2},
            "categories": {"device.read_sides": 1.25, "device.wip_save_verify": 0.75},
        }
    ])
    assert totals["reuse_count"] == 3
    assert totals["new_recordings"] == 2
    assert totals["device_control_s"] == pytest.approx(2.0)
    assert totals["elapsed_s"] == pytest.approx(12.5)


def test_jacobian_stops_early_within_repeat_error_margin(tmp_path, monkeypatch):
    from podgoai.record.jacobian import search_jacobian, shape_mae

    monkeypatch.setenv("PODGOAI_TAKES", str(tmp_path))

    def probe(tone, level):
        # Improvement from 0.5 to 0.45 is tiny (0.01 < repeat_error_margin 0.05)
        shape = [0.20 if tone >= 0.5 else 0.19] + [0.0] * 9
        return {
            "new_b_renders": 1,
            "clips": [{
                "id": "clip",
                "role": "typical",
                "active_rms_db": 0.0,
                "shape_delta": shape,
                "shape_distance": shape_mae(shape),
                "clip_samples": 0,
            }],
        }

    found = search_jacobian(
        0.5,
        0.5,
        probe,
        {"max_model_updates": 2, "repeat_error_margin": 0.05},
        chain_digest="chain",
        external_token="",
        di_ids=["clip"],
    )
    assert found["termination"] in ("converged_within_measurement_error", "retained_baseline_no_improvement")
    assert len(found["model_updates"]) == 1


def test_sustain_intersection_ignores_attack_spike_and_matches_sustain_gain():
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    # 15ms attack transient (A has +12 dB transient spike, B compressed), then 0.785s steady sustain (+3 dB in B), then 0.2s silence
    env_a = np.concatenate([
        np.full(int(0.015 * sr), 0.8),
        np.full(int(0.785 * sr), 0.2),
        np.zeros(int(0.2 * sr)),
    ])
    env_b = np.concatenate([
        np.full(int(0.015 * sr), 0.25),
        np.full(int(0.785 * sr), 0.2 * (10.0 ** (3.0 / 20.0))),
        np.zeros(int(0.2 * sr)),
    ])
    carrier = np.sin(2 * np.pi * 330.0 * t)
    tone_a = env_a * carrier
    tone_b = env_b * carrier
    rep = perceptual_report(tone_a, tone_b, tone_a, sr)
    ld = rep["loudness_and_dynamics"]
    assert ld["sustain_intersection_frames"] > 10
    assert ld["sustain_intersection_rms_diff_db"] == pytest.approx(3.0, abs=0.15)
    # Overall active RMS includes the 15ms spike so it is skewed below +3.0 dB, whereas sustain intersection isolates +3 dB
    assert ld["rms_diff_db"] < 2.8
