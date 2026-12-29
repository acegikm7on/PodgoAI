"""Input devices for the recorder. One device supplies both channels."""

from __future__ import annotations


def list_input_devices() -> list[dict]:
    import sounddevice as sd

    hosts = sd.query_hostapis()
    devices = []
    for index, info in enumerate(sd.query_devices()):
        inputs = int(info["max_input_channels"])
        if inputs <= 0:
            continue
        host = int(info["hostapi"])
        devices.append({
            "index": index,
            "name": info["name"],
            "inputs": inputs,
            "default_samplerate": int(info["default_samplerate"]),
            "hostapi": host,
            "host": hosts[host]["name"],
        })
    return devices


def _is_podgo_name(info: dict) -> bool:
    return "podgo" in info["name"].lower().replace(" ", "")


def _delivers_dry_input(info: dict) -> bool:
    """WDM-KS is the Windows endpoint that carries USB 3/4, the dry DI."""
    return int(info["inputs"]) >= 4 and "wdm-ks" in str(info.get("host", "")).lower()


def podgo_inputs(devices: list[dict]) -> list[dict]:
    """One POD Go, not every Windows driver that repeats its name.

    MME and DirectSound only deliver the processed pair on USB 1/2, and
    WASAPI exposes a single channel. Those names are the same pedal.
    """
    return [
        info for info in devices
        if _is_podgo_name(info) and _delivers_dry_input(info)
    ]


def find_podgo_input(devices: list[dict]) -> dict | None:
    """Return an unambiguous input; multiple pedals require explicit selection."""
    matches = podgo_inputs(devices)
    return matches[0] if len(matches) == 1 else None


def list_output_devices() -> list[dict]:
    import sounddevice as sd

    hosts = sd.query_hostapis()
    devices = []
    for index, info in enumerate(sd.query_devices()):
        outputs = int(info["max_output_channels"])
        if outputs <= 0:
            continue
        host = int(info["hostapi"])
        devices.append({
            "index": index,
            "name": info["name"],
            "outputs": outputs,
            "default_samplerate": int(info["default_samplerate"]),
            "hostapi": host,
            "host": hosts[host]["name"],
        })
    return devices


def find_podgo_listen_output(devices: list[dict]) -> dict | None:
    """Shared stereo USB 1/2; never use the four-channel reamp endpoint to listen."""
    matches=[d for d in devices if _is_podgo_name(d) and d['outputs']>=2
             and 'wasapi' in d.get('host','').lower()]
    return matches[0] if len(matches) == 1 else None


def find_podgo_output(devices: list[dict]) -> dict | None:
    """WDM-KS playback with USB 1–4. USB 3/4 is the reamp return into the input block."""
    matches = [
        info for info in devices
        if _is_podgo_name(info)
        and int(info["outputs"]) >= 4
        and "wdm-ks" in str(info.get("host", "")).lower()
    ]
    return matches[0] if len(matches) == 1 else None


def refresh_input_devices() -> list[dict]:
    """Refresh PortAudio's cached topology in an idle standalone recorder only.

    This is not a USB/driver reset. Never call while any local stream is open.
    The GUI serializes this with recording and playback. Headless jobs do not
    call it, since their process may have other audio work in progress.
    """
    import sounddevice as sd

    if getattr(sd, '_initialized', 1) > 0:
        sd._terminate()
    sd._initialize()
    return list_input_devices()


def input_identity(device: dict) -> tuple:
    # Names are not serial numbers. Duplicate identities require a new choice
    # after ANY inventory change; never persist the PortAudio index.
    return (device['name'], device['host'], int(device['inputs']))


def select_input(devices: list[dict], previous: dict | None = None,
                 require_choice: bool = False) -> dict | None:
    matches = podgo_inputs(devices)
    if previous is not None:
        same = [d for d in matches if input_identity(d) == input_identity(previous)]
        if len(same) == 1:
            return same[0]
    if len(matches) == 1 and not require_choice:
        return matches[0]
    return None


def input_problem(devices: list[dict]) -> str:
    if podgo_inputs(devices):
        return 'Please select a POD Go to record.'
    if any(_is_podgo_name(d) for d in devices):
        return ('POD Go is visible, but 4-channel input including DI is not accessible. '
                'Please check that it is running in a standard user environment and verify the Line 6 audio driver.')
    return 'Waiting for POD Go audio input · will rescan automatically when connected.'
