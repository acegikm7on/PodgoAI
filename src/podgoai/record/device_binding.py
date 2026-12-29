"""Explicit control/audio bindings scoped to a complete inventory fingerprint.

PortAudio names/indices are not USB serial numbers. Ambiguous physical mapping
requires an explicit choice; topology changes invalidate the selection.
"""
import hashlib
import json
from dataclasses import asdict


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inventory(audio_route="wdm-ks"):
    from podgoai.pedal.usb_transport import list_devices
    from podgoai.record.devices import list_input_devices, list_output_devices
    def podgo(d): return "podgo" in d["name"].lower().replace(" ", "")
    if audio_route not in ("asio", "wdm-ks"):
        raise ValueError("audio_route must be asio or wdm-ks")
    def matches_host(d):
        host = d["host"].lower()
        return host == "asio" if audio_route == "asio" else "wdm-ks" in host
    controls = [asdict(d) for d in list_devices()]
    inputs = [d for d in list_input_devices() if podgo(d) and d["inputs"] >= 4
              and matches_host(d)]
    outputs = [d for d in list_output_devices() if podgo(d) and d["outputs"] >= 4
               and matches_host(d)]
    payload = {"controls": controls, "inputs": inputs, "outputs": outputs}
    return {**payload, "inventory_id": fingerprint(payload), "stream_opened": False,
            "physical_mapping_proven": False}


def select(report, choice=None):
    if choice:
        if choice.get("inventory_id") != report["inventory_id"]:
            raise ValueError("device inventory changed; select the physical pair again")
        c = [d for d in report["controls"] if d["bus"] == choice.get("bus")
             and d["address"] == choice.get("address")]
        i = [d for d in report["inputs"] if d["index"] == choice.get("input")]
        o = [d for d in report["outputs"] if d["index"] == choice.get("output")]
        if choice.get("physical_pair_confirmed") is not True:
            raise ValueError("explicit physical control/audio pairing confirmation required")
        basis = "explicit_physical_choice"
    else:
        c, i, o = report["controls"], report["inputs"], report["outputs"]
        basis = "single_candidate_not_serial_verified"
        if not c or not i or not o:
            raise ValueError("no usable control/audio pair on the requested host")
    if len(c) != 1 or len(i) != 1 or len(o) != 1:
        raise ValueError("ambiguous control/audio pairing; explicit device selection required")
    if i[0]["hostapi"] != o[0]["hostapi"]:
        raise ValueError("input/output host APIs differ")
    binding = {"control": c[0], "input": i[0], "output": o[0],
        "inventory_id": report["inventory_id"], "pairing_basis": basis,
        "physical_mapping_proven": False}
    binding["device_id"] = fingerprint(binding)
    return binding


def resolve(binding, report):
    # Never silently replace a disappeared endpoint with the new first entry.
    if binding["inventory_id"] != report["inventory_id"]:
        raise ValueError("device topology changed; measurement blocked pending a new selection")
    if binding.get('device_id') != fingerprint({k:v for k,v in binding.items() if k != 'device_id'}):
        raise ValueError('device binding identity does not match its descriptors')
    expected = select(report, {"inventory_id": report["inventory_id"],
        "bus": binding["control"]["bus"], "address": binding["control"]["address"],
        "input": binding["input"]["index"], "output": binding["output"]["index"],
        "physical_pair_confirmed": True})
    for name in ("control", "input", "output"):
        if expected[name] != binding[name]: raise ValueError("bound device changed")
    return binding


ROUTE_RATE = 48_000
ROUTE_CHANNELS = 4


class RouteUnverified(RuntimeError):
    """The requested audio host has no single verified endpoint; no other host is substituted."""


def asio_route(sd=None):
    """Bind the one POD Go ASIO endpoint, or stop with route_unverified. Never falls back to WDM-KS.

    Enumeration and channel count are checked here; rate and signal are proven
    only by a stream and recorded separately.
    """
    if sd is None:
        import sounddevice as sd
    from podgoai.record.asio_probe import asio_pod_go
    try:
        index, name = asio_pod_go(sd)
    except ValueError as exc:
        raise RouteUnverified('route_unverified: '+str(exc)) from None
    row = sd.query_devices(index)
    channels_ok = min(row['max_input_channels'], row['max_output_channels']) >= ROUTE_CHANNELS
    if not channels_ok:
        raise RouteUnverified('route_unverified: ASIO endpoint lacks four inputs and outputs')
    return {'host': 'ASIO', 'device': index, 'name': name, 'channels': ROUTE_CHANNELS, 'rate': ROUTE_RATE,
            'evidence': {'enumerated': True, 'channels_ok': True, 'rate_ok': None, 'signal_received': None}}


def route_identity(route):
    """Capture-key part of a route: host, endpoint name, channel count and rate; never an index."""
    return {k: route.get(k) for k in ('host', 'name', 'channels', 'rate')}


def require_control(binding, info):
    if info is None:
        raise ValueError("control device identity unavailable")
    for key in ('bus','address','vendor_id','product_id','interface'):
        if key in binding['control'] and getattr(info,key,None) != binding['control'][key]:
            raise ValueError("control identity differs from bound physical pair: "+key)
