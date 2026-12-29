# EXPERIMENTAL: direct-device research path, not the durable MCP runner.
# Do not run on a working preset or concurrently with MCP USB ownership.
# Known limitations: docs/specs/10-audio-analysis-architecture.md.
"""Continuous ASIO Streaming Closed-Loop Tone/Level Optimizer for Line 6 POD Go.

Replaces slow file-based reamp/record round-trips with:
1. Persistent 48kHz ASIO duplex streaming (Reamp on USB 3/4, Capture on USB 1).
2. Phase-locked capture of exact same DI phrase loop across candidate evaluations.
3. In-memory online compare_same_di analysis directly feeding JacobianStrategy / OptimizationEngine.
"""
from __future__ import annotations

import os
os.environ["SD_ENABLE_ASIO"] = "1"

import sys
import time
import numpy as np
import sounddevice as sd

from podgoai.analyze import compare_same_di
from podgoai.pedal.device import PodGo
from podgoai.record.engine import Budget, History, OptimizationEngine, Step
from podgoai.record.feature_target import validate_target
from podgoai.record.jacobian import JacobianStrategy, STEP
from podgoai.record.optimize import LevelShapeObjective, _clamp, _candidate
from podgoai.record.reamp import latency_samples, place_reamp, resample
from podgoai.record.takes import read_wav, takes_dir


class StreamingAudioHarness:
    """Manages continuous ASIO duplex audio loop with sample-accurate phase tracking."""

    def __init__(
        self,
        di_samples: np.ndarray,
        rate: int = 48000,
        asio_device_idx: int | None = None,
        tail_silence_s: float = 0.0,
    ):
        self.rate = rate
        self.di = np.asarray(di_samples, dtype=np.float32).reshape(-1)
        self.di_len = len(self.di)
        pad_len = max(0, int(round(float(tail_silence_s) * rate)))
        loop_di = np.concatenate([self.di, np.zeros(pad_len, dtype=np.float32)]) if pad_len > 0 else self.di
        self.loop_len = len(loop_di)
        self.played_4ch = place_reamp(loop_di, outputs=4)

        if asio_device_idx is None:
            for idx, d in enumerate(sd.query_devices()):
                api = sd.query_hostapis()[d["hostapi"]]["name"]
                if "ASIO" in api and "pod" in d["name"].lower():
                    asio_device_idx = idx
                    break
        if asio_device_idx is None:
            raise RuntimeError("ASIO POD Go device not found.")
        self.asio_idx = asio_device_idx

        self.play_counter = 0
        self.rec_counter = 0
        self.wrap_count = 0
        self.last_wrap_rec_counter = 0
        self.driver_latency_samples = 0
        self.last_capture_timings: dict[str, float] = {}
        # Circular buffer holding up to 8 loops
        self.buffer_len = self.loop_len * 8
        self.rec_buffer = np.zeros(self.buffer_len, dtype=np.float32)
        self.stream = None

    def _callback(self, indata, outdata, frames, time_info, status):
        if status:
            print(f"[ASIO Warning: {status}]", file=sys.stderr)

        # Output exactly aligned with loop_len and record exact wrap sample index
        p_start = self.play_counter % self.loop_len
        if p_start == 0:
            self.wrap_count += 1
            self.last_wrap_rec_counter = self.rec_counter
        if p_start + frames <= self.loop_len:
            outdata[:] = self.played_4ch[p_start : p_start + frames]
        else:
            first = self.loop_len - p_start
            outdata[:first] = self.played_4ch[p_start:]
            second = frames - first
            outdata[first:] = self.played_4ch[:second]
            self.wrap_count += 1
            self.last_wrap_rec_counter = self.rec_counter + first
        self.play_counter += frames

        # Record USB 1 (Channel 0)
        r_start = self.rec_counter % self.buffer_len
        if r_start + frames <= self.buffer_len:
            self.rec_buffer[r_start : r_start + frames] = indata[:, 0]
        else:
            first = self.buffer_len - r_start
            self.rec_buffer[r_start:] = indata[:first, 0]
            second = frames - first
            self.rec_buffer[:second] = indata[first:, 0]
        self.rec_counter += frames

    def start(self):
        self.stream = sd.Stream(
            device=(self.asio_idx, self.asio_idx),
            samplerate=self.rate,
            channels=(4, 4),
            dtype="float32",
            blocksize=256,
            callback=self._callback,
        )
        self.stream.start()
        self.driver_latency_samples = latency_samples(self.stream.latency, self.rate)
        time.sleep(0.5)  # Warmup

    def capture_next_full_phrase(self, settling_ms: float = 200.0, tail_samples: int = 7200) -> np.ndarray:
        """Wait for settling, lock to exact callback wrap sample index, capture 1 full DI loop + tail."""
        t0 = time.perf_counter()
        time.sleep(max(0.0, settling_ms) / 1000.0)
        t_settled = time.perf_counter()

        settled_wrap = self.wrap_count
        deadline = t_settled + (self.loop_len / float(self.rate)) + 2.0
        while self.wrap_count <= settled_wrap:
            if time.perf_counter() > deadline:
                raise RuntimeError("timed out waiting for DI loop wrap in ASIO callback")
            time.sleep(0.005)
        rec_start = self.last_wrap_rec_counter + int(getattr(self, "driver_latency_samples", 0))
        t_wrapped = time.perf_counter()

        total_capture = self.di_len + int(tail_samples)
        target_rec = rec_start + total_capture
        cap_deadline = t_wrapped + (total_capture / float(self.rate)) + 2.0
        while self.rec_counter < target_rec:
            if time.perf_counter() > cap_deadline:
                raise RuntimeError("timed out waiting for ASIO capture completion")
            remaining_s = (target_rec - self.rec_counter) / float(self.rate)
            time.sleep(min(0.05, max(0.002, remaining_s * 0.5)))
        t_done = time.perf_counter()

        self.last_capture_timings = {
            "settling_s": round(t_settled - t0, 3),
            "wrap_wait_s": round(t_wrapped - t_settled, 3),
            "capture_wait_s": round(t_done - t_wrapped, 3),
        }

        # Extract exactly total_capture samples starting at the exact wrap sample
        indices = (rec_start + np.arange(total_capture, dtype=np.int64)) % self.buffer_len
        return self.rec_buffer[indices].copy()

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None


def optimize_live_scream808(
    pedal: PodGo,
    di_samples: np.ndarray,
    target: dict | None = None,
    max_evaluations: int = 8,
) -> dict:
    """Run real-time closed-loop Tone & Level optimization over continuous ASIO streaming."""
    target = target or {"active_rms_db": 0.0, "tolerance_db": 0.50}
    target = validate_target(target)

    pst = pedal.active_preset()
    orig_source_val = int(pst.input_params[0]) if pst.input_params else 1

    # Find Scream 808
    slot_idx = None
    scream_block = None
    for i, b in enumerate(pst.chain):
        if b and b.model_id == 93:
            slot_idx = i
            scream_block = b
            break
    if slot_idx is None:
        raise RuntimeError("HD2_DistScream808Mono not found in active preset chain.")

    from podgoai.preset.editor import PresetEditor

    raw_wire_index = slot_idx + 1
    param_names = PresetEditor(pst)._block_param_names(slot_idx)
    tone_idx = param_names.index("Tone") if "Tone" in param_names else 2
    level_idx = param_names.index("Level") if "Level" in param_names else 1
    orig_tone = scream_block.params[tone_idx] if len(scream_block.params) > tone_idx else 0.40
    orig_level = scream_block.params[level_idx] if len(scream_block.params) > level_idx else 0.40
    print(f"[*] Starting Scream 808 Optimization (Slot {slot_idx}, wire {raw_wire_index})")
    print(f"    Initial Knobs -> Tone: {orig_tone:.4f}, Level: {orig_level:.4f}")
    print(f"    Target -> Active RMS: {target['active_rms_db']} dB (±{target['tolerance_db']} dB)")

    # 1. Switch pedal input to USB 3/4 and guarantee restoration on any failure
    pedal.set_input_source(4, block_index=0)
    harness = None
    history = History()
    budget = Budget({"max_evaluations": max_evaluations})
    eval_log = []

    try:
        harness = StreamingAudioHarness(di_samples, rate=48000)
        harness.start()
        print("[*] Continuous ASIO duplex stream started.")

        # Step A: Capture Baseline Tone A (Bypass Scream 808 to get Clean reference A)
        print("[*] Measuring Baseline Clean Tone A (Bypassing Scream 808)...")
        pedal.set_block_enabled(raw_wire_index, False)
        tone_a = harness.capture_next_full_phrase(settling_ms=250.0)

        # Step B: Turn Scream 808 ON and define streaming probe
        pedal.set_block_enabled(raw_wire_index, True)

        def _safe_set_param(param_idx: int, val: float, retries: int = 2):
            for attempt in range(retries + 1):
                try:
                    pedal._transport.drain(20)
                except Exception:
                    pass
                try:
                    pedal.set_param(raw_wire_index, param_idx, float(val))
                    time.sleep(0.04)
                    return True
                except Exception as e:
                    if attempt == retries:
                        raise
                    time.sleep(0.1)

        last_tone = None
        last_level = None

        def streaming_probe(tone: float, level: float) -> dict:
            nonlocal last_tone, last_level
            t_set0 = time.perf_counter()
            if last_tone is None or abs(last_tone - tone) > 1e-4:
                _safe_set_param(tone_idx, tone)
                last_tone = tone
            if last_level is None or abs(last_level - level) > 1e-4:
                _safe_set_param(level_idx, level)
                last_level = level
            cmd_rtt = (time.perf_counter() - t_set0) * 1000.0

            # Capture settled audio for candidate B
            tone_b = harness.capture_next_full_phrase(settling_ms=200.0)

            # Analyze using existing standard compare_same_di (skip ViSQOL during search)
            cmp_res = compare_same_di(tone_a, tone_b, harness.di, 48000, include_visqol=False)
            delta = cmp_res.get("tone_b_minus_a", {})
            # Experimental path shares the standard weighted score; missing data
            # must never become a perfect zero-distance candidate.
            from podgoai.analyze.weighting import weighted_mae
            shape = delta.get("shape_delta")
            if (delta.get("measurement_valid") is not True or weighted_mae(shape) is None
                    or delta.get("active_rms_db") is None or delta.get("shape_distance") is None):
                raise RuntimeError("invalid weighted ten-band streaming measurement")
            rms = float(delta["active_rms_db"])
            dist = float(delta["shape_distance"])
            valid = True

            metrics = {
                "clips": [
                    {
                        "id": "phrase_loop",
                        "active_rms_db": rms,
                        "shape_delta": shape,
                        "shape_distance": dist,
                        "clip_samples": 0,
                        "measurement_valid": valid,
                    }
                ]
            }

            eval_idx = len(eval_log) + 1
            print(f"  [Eval #{eval_idx}] Tone={tone:.4f}, Level={level:.4f} | RTT={cmd_rtt:.1f}ms | B-minus-A RMS={rms:+.2f} dB | Shape Dist={dist:.4f}")
            eval_log.append({
                "eval": eval_idx,
                "tone": tone,
                "level": level,
                "rtt_ms": cmd_rtt,
                "rms_db": rms,
                "shape_dist": dist,
            })
            return metrics

        # Step C: Optimization Strategy (Jacobian local search)
        start_tone = orig_tone
        start_level = orig_level
        strategy = JacobianStrategy(
            start_tone=start_tone,
            start_level=start_level,
            prior=None,
            chain_digest="streaming_live_digest",
            external_token="live_token",
            di_ids=["phrase_loop"],
            target=target,
            radius=STEP,
        )

        class _ProbeEvaluator:
            def evaluate(self, params: dict) -> dict:
                return streaming_probe(params["tone"], params["level"])

        print("[*] Running Closed-Loop Optimization Engine...")
        engine = OptimizationEngine()
        engine.run(
            strategy,
            _ProbeEvaluator(),
            LevelShapeObjective(target),
            history,
            budget,
            target,
            context={},
        )

        best_trial = history.best_feasible()
        feasible = best_trial is not None
        if not best_trial and history.trials:
            best_trial = min(history.trials, key=lambda t: t.loss if t.loss is not None else 999.0)
        best_cand = _candidate(best_trial) if best_trial else None

        print("\n" + "=" * 74)
        print("STREAMING OPTIMIZATION RESULTS")
        print("=" * 74)
        if best_cand:
            status_str = "SUCCESS (Found Feasible Optimum)" if feasible else "CONVERGED (Best Loss Candidate)"
            print(f"  * Status: {status_str}")
            print(f"  * Best Tone:  {best_cand['tone']:.4f}")
            print(f"  * Best Level: {best_cand['level']:.4f}")
            b_clip = (best_cand.get("clips") or [{}])[0]
            print(f"  * Result RMS: {b_clip.get('active_rms_db'):+.2f} dB (Target: {target['active_rms_db']} dB)")
            print(f"  * Shape Distance: {b_clip.get('shape_distance'):.4f}")
            # Apply best knobs to pedal
            _safe_set_param(tone_idx, float(best_cand["tone"]))
            _safe_set_param(level_idx, float(best_cand["level"]))
            print("  * Applied best parameters to Line 6 POD Go hardware.")
        else:
            print(f"  * Status: INCOMPLETE (No candidate evaluated)")

        return {
            "ok": best_cand is not None,
            "best": best_cand,
            "trials": history.trials,
            "eval_log": eval_log,
        }

    finally:
        if harness is not None:
            harness.stop()
        time.sleep(0.4)
        try:
            pedal._transport.drain(50)
            pedal._transport.drain(50)
            pedal.set_input_source(orig_source_val, block_index=0)
            print(f"[*] Input Source restored to Guitar (val={orig_source_val}).")
        except Exception as e:
            print(f"Cleanup error: {e}")
        finally:
            pedal.disconnect()
            print("[*] Disconnected.")


def measure_snapshots_streaming(
    pedal,
    di_samples: np.ndarray,
    rate: int,
    snapshot_a: int,
    snapshots_b: list[int],
    *,
    settling_ms: float = 200.0,
    tail_samples: int = 7200,
    include_visqol: bool = False,
    delay_spec: dict | None = None,
    asio_device_idx: int | None = None,
    harness_cls=StreamingAudioHarness,
) -> dict:
    """Measure one reference snapshot A against multiple snapshots B in a single ASIO stream.

    Keeps USB ownership on the caller's PodGoControl, switches input_source to
    'USB 3/4' once, captures A and all B snapshots without reopening the stream,
    guarantees snapshot/input_source restoration with readback verification, and
    runs signal-aligned compare_same_di (with optional ViSQOL skip for search).
    """
    if not (0 <= int(snapshot_a) <= 3):
        raise ValueError("snapshot_a must be in 0..3")
    targets_b = [int(s) for s in snapshots_b]
    if not targets_b or any(not (0 <= s <= 3) or s == int(snapshot_a) for s in targets_b):
        raise ValueError("snapshots_b must be non-empty snapshot indices in 0..3 distinct from snapshot_a")

    di = np.asarray(di_samples, dtype=np.float32).reshape(-1)
    if di.size == 0 or not np.all(np.isfinite(di)):
        raise ValueError("di_samples must be non-empty and finite")
    if rate <= 0:
        raise ValueError("rate must be positive")
    di_48k = di if rate == 48000 else np.asarray(resample(di, rate, 48000), dtype=np.float32)
    tail = max(int(tail_samples), 7200)

    orig_status = pedal.status()
    orig_snapshot = int(orig_status["snapshot"])
    orig_input = ((orig_status.get("input") or {}).get("@input") or {}).get("source") or "Guitar"
    valid_snaps = {int(s["index"]) for s in (orig_status.get("snapshots") or []) if s.get("valid")} or None

    def _switch_snap(target_idx: int) -> None:
        try:
            pedal.set_snapshot(target_idx, known_valid_snapshots=valid_snaps)
        except TypeError:
            pedal.set_snapshot(target_idx)

    t0 = time.perf_counter()
    switched_input = False
    harness = None
    captured_a = None
    captured_b: dict[int, np.ndarray] = {}
    restoration_errors: list[str] = []
    restoration_verified = False
    input_switch_s = 0.0
    stream_start_s = 0.0
    per_snapshot_timings: list[dict] = []

    try:
        if orig_input != "USB 3/4":
            ti0 = time.perf_counter()
            pedal.set_input_source("USB 3/4")
            input_switch_s = round(time.perf_counter() - ti0, 3)
            switched_input = True

        ts0 = time.perf_counter()
        harness = harness_cls(di_48k, rate=48000, asio_device_idx=asio_device_idx, tail_silence_s=1.0)
        harness.start()
        stream_start_s = round(time.perf_counter() - ts0, 3)

        tu0 = time.perf_counter()
        if orig_snapshot != int(snapshot_a):
            _switch_snap(int(snapshot_a))
        usb_a_s = round(time.perf_counter() - tu0, 3)
        captured_a = harness.capture_next_full_phrase(settling_ms=settling_ms, tail_samples=tail)
        per_snapshot_timings.append({
            "snapshot": int(snapshot_a),
            "role": "A",
            "usb_switch_s": usb_a_s,
            **dict(getattr(harness, "last_capture_timings", {})),
        })

        for snap_b in targets_b:
            tub0 = time.perf_counter()
            _switch_snap(snap_b)
            usb_b_s = round(time.perf_counter() - tub0, 3)
            captured_b[snap_b] = harness.capture_next_full_phrase(settling_ms=settling_ms, tail_samples=tail)
            per_snapshot_timings.append({
                "snapshot": snap_b,
                "role": "B",
                "usb_switch_s": usb_b_s,
                **dict(getattr(harness, "last_capture_timings", {})),
            })
    finally:
        tr0 = time.perf_counter()
        if harness is not None:
            harness.stop()
        try:
            _switch_snap(orig_snapshot)
        except Exception as exc:
            restoration_errors.append(f"snapshot restore failed: {exc}")
        try:
            if switched_input:
                pedal.set_input_source(orig_input)
        except Exception as exc:
            restoration_errors.append(f"input_source restore failed: {exc}")
        try:
            post = pedal.status()
            post_snap = int(post["snapshot"])
            post_in = ((post.get("input") or {}).get("@input") or {}).get("source")
            if post_snap != orig_snapshot:
                restoration_errors.append(f"snapshot mismatch after restore: {post_snap} != {orig_snapshot}")
            if post_in != orig_input:
                restoration_errors.append(f"input_source mismatch after restore: {post_in} != {orig_input}")
            restoration_verified = not restoration_errors
        except Exception as exc:
            restoration_errors.append(f"post-restore status readback failed: {exc}")
        restore_s = round(time.perf_counter() - tr0, 3)

    t_capture_end = time.perf_counter()
    from podgoai.analyze.alignment import residual_delay

    results = {}
    all_aligned = True
    all_ab_aligned = True
    for snap_b, tone_b in captured_b.items():
        cmp_res = compare_same_di(captured_a, tone_b, di_48k, 48000, include_visqol=include_visqol)
        align_ok = bool((cmp_res.get("alignment") or {}).get("verified"))
        ab_align = residual_delay(captured_a, tone_b, 48000)
        ab_ok = bool(ab_align.get("verified") and abs(ab_align.get("lag_ms", 999)) <= 2)
        if not align_ok:
            all_aligned = False
        if not ab_ok:
            all_ab_aligned = False
        delay_metrics = None
        if delay_spec is not None:
            from podgoai.analyze.delay import analyze_rhythmic_delay

            atk_db = (cmp_res.get("tone_b_minus_a") or {}).get("attack_sustain_db")
            delay_metrics = analyze_rhythmic_delay(
                captured_a,
                tone_b,
                48000,
                bpm=delay_spec.get("bpm"),
                subdivision=delay_spec.get("subdivision", 0.75),
                target_ms=delay_spec.get("target_ms"),
                search_window_ms=float(delay_spec.get("search_window_ms", 80.0)),
                dry_attack_b_minus_a_db=atk_db,
            )
        results[str(snap_b)] = {
            "snapshot_a": int(snapshot_a),
            "snapshot_b": snap_b,
            "valid": align_ok or ab_ok,
            "alignment_verified": align_ok,
            "ab_alignment_verified": ab_ok,
            "ab_alignment": ab_align,
            "tone_b_minus_a": cmp_res.get("tone_b_minus_a"),
            "alignment": cmp_res.get("alignment"),
            "rhythmic_delay": delay_metrics,
        }
    t_end = time.perf_counter()

    return {
        "ok": restoration_verified and (all_aligned or all_ab_aligned) and len(results) == len(targets_b),
        "stream_reused": True,
        "snapshot_a": int(snapshot_a),
        "snapshots_b": targets_b,
        "include_visqol": include_visqol,
        "all_aligned": all_aligned,
        "all_ab_aligned": all_ab_aligned,
        "restoration_verified": restoration_verified,
        "restoration_errors": restoration_errors,
        "results": results,
        "timings": {
            "input_switch_s": input_switch_s,
            "stream_start_s": stream_start_s,
            "per_snapshot": per_snapshot_timings,
            "restore_s": restore_s,
            "capture_total_s": round(t_capture_end - t0, 3),
            "analyze_total_s": round(t_end - t_capture_end, 3),
            "total_s": round(t_end - t0, 3),
        },
    }
