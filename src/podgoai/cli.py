"""Command line for the connected POD Go. Prints JSON on stdout.

    podgo status
    podgo presets --setlist user
    podgo recall --setlist user --slot 04A
    podgo param --slot 0 --name Drive --value 5
    podgo bypass --slot 1 --off
    podgo model --slot 0 --name "Line 6 Clarity"
    podgo snapshot --index 2
    podgo save --name "My Preset"

Logs go to stderr. Exit code 0 means the pedal accepted the command and,
where a readback exists, the readback matched.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from podgoai.tone.control import ControlError, PodGoControl, search_models
from podgoai.preset import model_names
from podgoai.pedal.usb_transport import TransportError, list_devices


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        if args.command == "models":
            result = {"ok": True, "models": search_models(args.query, args.limit)}
        elif args.command == "names":
            if args.style:
                model_names.set_style(args.style)
            result = {"ok": True, "style": model_names.style()}
        elif args.command == "devices":
            result = {
                "ok": True,
                "devices": [
                    {
                        "product": item.product_name,
                        "product_id": item.product_id,
                        "bus": item.bus,
                        "address": item.address,
                    }
                    for item in list_devices()
                ],
            }
        else:
            pedal = PodGoControl()
            try:
                pedal.open(args.bus, args.address)
                result = _run(pedal, args)
            finally:
                pedal.close()
    except (ControlError, TransportError, OSError, ValueError) as exc:
        _emit({"ok": False, "error": str(exc)})
        return 1
    _emit(result)
    return 0 if result.get("ok", True) else 1


def _emit(payload: dict) -> None:
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


def _run(pedal: PodGoControl, args: argparse.Namespace) -> dict:
    command = args.command
    if command == "status":
        return pedal.status()
    if command == "setlists":
        return pedal.list_setlists()
    if command == "presets":
        return pedal.list_presets(args.setlist)
    if command == "active":
        return pedal.active()
    if command == "recall":
        return pedal.recall(args.setlist, args.slot)
    if command == "snapshot":
        return pedal.set_snapshot(args.index)
    if command == "snapshot-rename":
        return pedal.rename_snapshot(args.index, args.name)
    if command == "snapshot-color":
        return pedal.set_snapshot_color(args.index, args.color)
    if command == "snapshot-copy":
        return pedal.copy_snapshot(args.index)
    if command == "snapshot-enable":
        if args.on == args.off:
            raise ControlError("pass either --on or --off")
        return pedal.set_snapshot_block_enabled(args.slot, args.index, args.on)
    if command == "snapshot-param":
        if args.on == args.off:
            raise ControlError("pass either --on or --off")
        return pedal.set_snapshot_param(args.slot, args.name, args.on)
    if command == "tempo-sync":
        if args.on == args.off:
            raise ControlError("pass either --on or --off")
        return pedal.set_tempo_sync(args.slot, args.on, args.note)
    if command == "input":
        return pedal.set_input_source(args.source)
    if command == "gate":
        if args.on == args.off and args.threshold is None and args.decay is None:
            raise ControlError("pass --on/--off, --threshold, or --decay")
        enabled = True if args.on else False if args.off else None
        return pedal.set_gate(enabled, args.threshold, args.decay)
    if command == "snapshot-paste":
        payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
        settings = payload.get("settings", payload) if isinstance(payload, dict) else None
        if not isinstance(settings, dict):
            raise ControlError("--file must be JSON from snapshot-copy")
        return pedal.paste_snapshot(args.index, settings)
    if command == "param":
        return pedal.set_param(args.slot, args.name, args.value)
    if command == "bypass":
        if args.on == args.off:
            raise ControlError("pass either --on or --off")
        return pedal.set_bypass(args.slot, args.on)
    if command == "controller":
        return pedal.assign_controller(
            args.slot,
            args.name,
            None if args.clear else args.source,
            clear=args.clear,
            minimum=args.min,
            maximum=args.max,
        )
    if command == "global-eq":
        if args.on and args.off:
            raise ControlError("pass either --on or --off")
        enabled = True if args.on else False if args.off else None
        return pedal.set_global_eq(
            enabled,
            args.low_peak_gain,
            args.reset,
            low_peak_freq=args.low_peak_freq,
            low_peak_q=args.low_peak_q,
            mid_gain=args.mid_gain,
            low_cut_freq=args.low_cut_freq,
            high_cut_freq=args.high_cut_freq,
        )
    if command == "tempo":
        return pedal.set_tempo(args.bpm)
    if command == "bypass-assign":
        return pedal.assign_bypass(args.slot, args.target)
    if command == "preset-move":
        return pedal.reorder_presets(args.src, args.dest)
    if command == "ir-list":
        return pedal.list_irs()
    if command == "ir-clear":
        return pedal.clear_ir(args.slot)
    if command == "model":
        return pedal.set_model(args.slot, args.name)
    if command == "move":
        return pedal.move_block(args.src, args.dest)
    if command == "clear":
        return pedal.clear_slot(args.slot)
    if command == "save":
        return pedal.save_preset(args.name, args.setlist, args.slot, verify_storage=True)
    if command == "export":
        return pedal.export_pgp(args.path, args.setlist, args.slot)
    if command == "import":
        return pedal.import_pgp(args.path, args.setlist, args.slot)
    if command == "backup":
        return pedal.backup_preset()
    if command == "midi-ports":
        from podgoai.pedal.midi import list_ports
        return {"ok": True, "ports": list_ports()}
    if command == "footswitch":
        return pedal.midi_footswitch(args.fs, on=not args.off)
    if command == "tap":
        return pedal.midi_tap()
    if command == "cc":
        return pedal.midi_cc(args.cc, args.value)
    raise ControlError(f"unknown command {command}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podgo",
        description="Control a Line 6 POD Go from the command line. No GUI.",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--bus", type=int, default=None, help="USB bus, with --address")
    parser.add_argument(
        "--address", type=int, default=None, help="USB address, with --bus"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="list connected Line 6 pedals without claiming USB")
    names = sub.add_parser("names", help="show POD Go names or the real gear names")
    names.add_argument(
        "style",
        nargs="?",
        choices=["podgo", "hardware"],
        help="podgo restores pedal names; hardware shows the gear they are based on",
    )
    sub.add_parser("status", help="firmware, active preset, chain, MIDI port")
    sub.add_parser("setlists", help="Factory / User names")
    presets = sub.add_parser("presets", help="128 preset names in one setlist")
    presets.add_argument("--setlist", default="0", help="0, 1, factory, or user")
    sub.add_parser("active", help="same as status")

    recall = sub.add_parser("recall", help="load a preset on the pedal")
    recall.add_argument("--setlist", default="0")
    recall.add_argument("--slot", required=True, help="0-127 or a label like 04A")

    snapshot = sub.add_parser("snapshot", help="select snapshot 0-3")
    snapshot.add_argument("--index", type=int, required=True)
    snap_rename = sub.add_parser("snapshot-rename", help="rename a snapshot")
    snap_rename.add_argument("--index", type=int, required=True)
    snap_rename.add_argument("--name", required=True)
    snap_color = sub.add_parser("snapshot-color", help="set a snapshot LED color")
    snap_color.add_argument("--index", type=int, required=True)
    snap_color.add_argument("--color", required=True, help="0-11 or a name such as Red")
    snap_copy = sub.add_parser("snapshot-copy", help="read one snapshot's settings")
    snap_copy.add_argument("--index", type=int, required=True)
    snap_paste = sub.add_parser(
        "snapshot-paste", help="write settings from a snapshot-copy JSON file"
    )
    snap_paste.add_argument("--index", type=int, required=True)
    snap_paste.add_argument("--file", required=True)
    snap_enable = sub.add_parser(
        "snapshot-enable", help="turn a block on or off inside one snapshot"
    )
    snap_enable.add_argument("--slot", required=True)
    snap_enable.add_argument("--index", type=int, required=True)
    snap_enable_state = snap_enable.add_mutually_exclusive_group(required=True)
    snap_enable_state.add_argument("--on", action="store_true")
    snap_enable_state.add_argument("--off", action="store_true")
    snap_param = sub.add_parser(
        "snapshot-param", help="store a separate knob value in each snapshot"
    )
    snap_param.add_argument("--slot", required=True)
    snap_param.add_argument("--name", required=True)
    snap_param_state = snap_param.add_mutually_exclusive_group(required=True)
    snap_param_state.add_argument("--on", action="store_true")
    snap_param_state.add_argument("--off", action="store_true")
    tempo = sub.add_parser("tempo-sync", help="tap tempo or a fixed time")
    tempo.add_argument("--slot", required=True)
    tempo_state = tempo.add_mutually_exclusive_group(required=True)
    tempo_state.add_argument("--on", action="store_true")
    tempo_state.add_argument("--off", action="store_true")
    tempo.add_argument("--note", default=None, help="division such as 1/8 or 1/4 Dotted")
    source = sub.add_parser("input", help="select the input block source")
    source.add_argument("--source", required=True, help="Guitar or USB 3/4")
    gate = sub.add_parser("gate", help="input noise gate")
    gate.add_argument("--on", action="store_true")
    gate.add_argument("--off", action="store_true")
    gate.add_argument("--threshold", type=float, default=None)
    gate.add_argument("--decay", type=float, default=None)

    param = sub.add_parser("param", help="set one block, input, or output parameter")
    param.add_argument("--slot", required=True, help="block number, or input/output")
    param.add_argument("--name", required=True, help="parameter name, e.g. Drive")
    param.add_argument("--value", required=True, help="number, or on/off")

    bypass = sub.add_parser("bypass", help="enable or bypass a block")
    bypass.add_argument("--slot", required=True)
    group = bypass.add_mutually_exclusive_group(required=True)
    group.add_argument("--on", action="store_true")
    group.add_argument("--off", action="store_true")

    controller = sub.add_parser(
        "controller",
        help="assign a knob to EXP 1, EXP 2, FS1-FS8, or Snapshots",
    )
    controller.add_argument("--slot", required=True)
    controller.add_argument("--name", required=True, help="parameter name, e.g. Drive")
    controller.add_argument("--source", default=None, help="EXP 1, FS3, Snapshots")
    controller.add_argument("--clear", action="store_true", help="remove the assignment")
    controller.add_argument("--min", type=float, default=None, help="minimum, 0 to 1")
    controller.add_argument("--max", type=float, default=None, help="maximum, 0 to 1")

    geq = sub.add_parser("global-eq", help="Global EQ parameters confirmed on the pedal")
    geq.add_argument("--on", action="store_true")
    geq.add_argument("--off", action="store_true")
    geq.add_argument("--low-peak-freq", type=float, default=None, help="Low Peak frequency in Hz")
    geq.add_argument("--low-peak-q", type=float, default=None, help="Low Peak Q")
    geq.add_argument("--low-peak-gain", type=float, default=None, help="Low Peak gain in dB")
    geq.add_argument("--mid-gain", type=float, default=None, help="Mid gain in dB")
    geq.add_argument("--low-cut-freq", type=float, default=None, help="Low Cut frequency in Hz")
    geq.add_argument("--high-cut-freq", type=float, default=None, help="High Cut frequency in Hz")
    geq.add_argument("--reset", action="store_true")

    tempo = sub.add_parser("tempo", help="set the tempo in BPM")
    tempo.add_argument("--bpm", type=float, required=True)

    assigned = sub.add_parser(
        "bypass-assign",
        help="assign a block's bypass to FS1-FS8 or EXP Toe",
    )
    assigned.add_argument("--slot", required=True)
    assigned.add_argument("--target", required=True, help="FS3, EXP Toe, or none")

    preset_move = sub.add_parser(
        "preset-move",
        help="insert a User preset at another slot; slots between them shift",
    )
    preset_move.add_argument("--src", required=True, help="bank/letter preset label or 0-127")
    preset_move.add_argument("--dest", required=True, help="slot that receives the preset")

    sub.add_parser("ir-list", help="list impulse responses on the pedal")
    ir_clear = sub.add_parser("ir-clear", help="delete one IR slot (1-128)")
    ir_clear.add_argument("--slot", type=int, required=True, help="librarian slot, 1-based")

    model = sub.add_parser(
        "model",
        help="replace the model in a chain slot",
    )
    model.add_argument("--slot", required=True)
    model.add_argument(
        "--name",
        required=True,
        help="symbol or display name; an effect in a fixed slot is applied through a .pgp",
    )

    move = sub.add_parser("move", help="move a block to another chain slot")
    move.add_argument("--src", required=True)
    move.add_argument("--dest", required=True)

    clear = sub.add_parser(
        "clear",
        help="empty a chain slot; a fixed block is removed through a .pgp and saved",
    )
    clear.add_argument("--slot", required=True)

    save = sub.add_parser("save", help="write the edit buffer into a preset slot")
    save.add_argument("--name", default=None)
    save.add_argument("--setlist", default=None)
    save.add_argument("--slot", default=None, help="defaults to the active preset")

    export = sub.add_parser("export", help="write a preset to a .pgp file")
    export.add_argument("--path", required=True)
    export.add_argument("--setlist", default=None, help="factory, user, or 0/1")
    export.add_argument(
        "--slot", default=None, help="bank/letter preset label or 0-127; default is the active preset"
    )
    imported = sub.add_parser(
        "import",
        help="write a .pgp chain onto a pedal slot and save it",
    )
    imported.add_argument("--path", required=True)
    imported.add_argument("--setlist", default=None, help="factory, user, or 0/1")
    imported.add_argument(
        "--slot", default=None, help="bank/letter preset label or 0-127; default is the active preset"
    )
    sub.add_parser(
        "backup",
        help="save the active preset as .pgp in Documents/Line 6/POD Go/Backups",
    )

    sub.add_parser("midi-ports", help="list MIDI outputs")
    foot = sub.add_parser("footswitch", help="send FS1-FS8 over MIDI")
    foot.add_argument("--fs", type=int, required=True)
    foot.add_argument("--off", action="store_true")
    sub.add_parser("tap", help="send MIDI tap tempo")
    cc = sub.add_parser("cc", help="send a MIDI control change")
    cc.add_argument("--cc", type=int, required=True)
    cc.add_argument("--value", type=int, required=True)

    models = sub.add_parser("models", help="search the offline model catalog")
    models.add_argument("--query", required=True)
    models.add_argument("--limit", type=int, default=20)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
