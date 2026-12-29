"""Sending MIDI messages to the POD Go.

Linux uses ALSA `amidi`. Windows uses winmm (no extra driver): the POD Go
exposes a class-compliant MIDI port on USB interface 4. Standard MIDI is
enough for preset recall, snapshots and footswitches, independently of the
vendor session on interface 0.

Official POD Go MIDI table (Owner's Manual):
- Program Change (channel 1): preset recall 0-127 of the active setlist.
- CC 69: snapshot (0-3).
- CC 49-56: footswitches FS1-FS8.
- CC 68: tap tempo.  CC 1/2: expression pedals.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys

from podgoai.pedal.write_watch import mark_write_sent

log = logging.getLogger(__name__)

PORT_NAME_HINT = "POD Go"

# Channel 1 (status nibble 0). Program Change = 0xC0.
PROGRAM_CHANGE = 0xC0
CONTROL_CHANGE = 0xB0

CC_SETLIST = 32  # Bank Select LSB: selects the setlist (0=Factory, 1=User)
CC_SNAPSHOT = 69
CC_TAP_TEMPO = 68
CC_FS_BASE = 49  # FS1=49 ... FS8=56
CC_EXP1 = 1
CC_EXP2 = 2


class MidiError(Exception):
    """Failed to send MIDI to the POD Go."""


def split_messages(data: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Split a raw byte string into channel messages (CC is 3 bytes, PC is 2)."""
    messages: list[tuple[int, ...]] = []
    i = 0
    while i < len(data):
        status = data[i] & 0xFF
        kind = status & 0xF0
        if kind in (0xC0, 0xD0):
            size = 2
        elif kind in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
            size = 3
        else:
            raise MidiError(f"unsupported MIDI status {status:#04x}")
        chunk = data[i:i + size]
        if len(chunk) < size:
            raise MidiError(f"truncated MIDI message at byte {i}")
        messages.append(tuple(b & 0xFF for b in chunk))
        i += size
    return messages


def list_ports(hint: str | None = None) -> list[str]:
    """MIDI output ports. On Windows each entry is ``winmm:<id>:<name>``."""
    if sys.platform == "win32":
        ports = _winmm_ports()
    else:
        ports = _alsa_ports()
    if hint is None:
        return ports
    needle = hint.lower()
    return [port for port in ports if needle in port.lower()]


def find_port(hint: str = PORT_NAME_HINT) -> str | None:
    """Return the POD Go MIDI port, or None if it is not connected."""
    matches = list_ports(hint)
    return matches[0] if matches else None


def _alsa_ports() -> list[str]:
    if shutil.which("amidi") is None:
        raise MidiError("'amidi' not found (install alsa-utils)")
    out = subprocess.run(
        ["amidi", "-l"], capture_output=True, text=True, check=False
    ).stdout
    ports: list[str] = []
    for line in out.splitlines():
        match = re.search(r"(hw:\S+)", line)
        if match:
            ports.append(f"{match.group(1)} {line.strip()}")
    return ports


def _winmm_ports() -> list[str]:
    import ctypes
    from ctypes import wintypes

    class MidiOutCaps(ctypes.Structure):
        _fields_ = [
            ("wMid", wintypes.WORD),
            ("wPid", wintypes.WORD),
            ("vDriverVersion", wintypes.UINT),
            ("szPname", wintypes.WCHAR * 32),
            ("wTechnology", wintypes.WORD),
            ("wVoices", wintypes.WORD),
            ("wNotes", wintypes.WORD),
            ("wChannelMask", wintypes.WORD),
            ("dwSupport", wintypes.DWORD),
        ]

    winmm = ctypes.WinDLL("winmm")
    winmm.midiOutGetNumDevs.restype = wintypes.UINT
    winmm.midiOutGetDevCapsW.argtypes = [
        wintypes.UINT, ctypes.c_void_p, wintypes.UINT
    ]
    winmm.midiOutGetDevCapsW.restype = wintypes.UINT
    count = int(winmm.midiOutGetNumDevs())
    caps = MidiOutCaps()
    ports: list[str] = []
    for index in range(count):
        err = winmm.midiOutGetDevCapsW(
            index, ctypes.byref(caps), ctypes.sizeof(caps)
        )
        if err != 0:
            continue
        name = caps.szPname.split("\x00", 1)[0]
        ports.append(f"winmm:{index}:{name}")
    return ports


class MidiOut:
    """MIDI output to the POD Go (ALSA on Linux, winmm on Windows)."""

    def __init__(self, port: str | None = None) -> None:
        self.port = port or find_port()
        self._handle = None
        if self.port is None:
            raise MidiError(
                "POD Go MIDI port not found. Is it connected?"
            )
        if sys.platform == "win32":
            self._handle = _winmm_open(self.port)

    def close(self) -> None:
        if self._handle is None:
            return
        import ctypes
        from ctypes import wintypes

        winmm = ctypes.WinDLL("winmm")
        winmm.midiOutClose.argtypes = [wintypes.HANDLE]
        winmm.midiOutClose.restype = wintypes.UINT
        winmm.midiOutClose(self._handle)
        self._handle = None

    def _send(self, *data: int) -> None:
        if sys.platform == "win32":
            self._send_winmm(*data)
            return
        hexstr = " ".join(f"{b & 0xFF:02X}" for b in data)
        alsa_port = self.port.split()[0]
        res = subprocess.run(
            ["amidi", "-p", alsa_port, "-S", hexstr],
            capture_output=True, text=True, check=False,
        )
        mark_write_sent()
        if res.returncode != 0:
            raise MidiError(f"amidi failed sending {hexstr!r}: {res.stderr.strip()}")
        log.debug("MIDI -> %s: %s", alsa_port, hexstr)

    def _send_winmm(self, *data: int) -> None:
        import ctypes
        from ctypes import wintypes

        if self._handle is None:
            raise MidiError("Windows MIDI port is closed")
        winmm = ctypes.WinDLL("winmm")
        winmm.midiOutShortMsg.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        winmm.midiOutShortMsg.restype = wintypes.UINT
        for message in split_messages(tuple(data)):
            packed = message[0]
            if len(message) > 1:
                packed |= message[1] << 8
            if len(message) > 2:
                packed |= message[2] << 16
            err = winmm.midiOutShortMsg(self._handle, packed)
            if err != 0:
                raise MidiError(f"midiOutShortMsg failed ({err}) for {message}")
            mark_write_sent()
        log.debug("MIDI -> %s: %s", self.port, data)

    def program_change(self, preset: int) -> None:
        """Recall preset 0-127 of the active setlist."""
        if not 0 <= preset <= 127:
            raise ValueError(f"preset out of range 0-127: {preset}")
        self._send(PROGRAM_CHANGE, preset)

    def select_setlist(self, setlist: int) -> None:
        """Select the setlist (CC32): 0=Factory, 1=User."""
        if not 0 <= setlist <= 127:
            raise ValueError(f"setlist out of range: {setlist}")
        self.control_change(CC_SETLIST, setlist)

    def recall(self, setlist: int, preset: int) -> None:
        """Recall a preset from a specific setlist: CC32 (setlist) + PC,
        in a single message to guarantee ordering on the pedal."""
        if not 0 <= setlist <= 127:
            raise ValueError(f"setlist out of range: {setlist}")
        if not 0 <= preset <= 127:
            raise ValueError(f"preset out of range 0-127: {preset}")
        self._send(CONTROL_CHANGE, CC_SETLIST, setlist, PROGRAM_CHANGE, preset)

    def control_change(self, cc: int, value: int) -> None:
        self._send(CONTROL_CHANGE, cc, value)

    def snapshot(self, n: int) -> None:
        """Select snapshot 0-3 (CC 69)."""
        if not 0 <= n <= 3:
            raise ValueError(f"snapshot out of range 0-3: {n}")
        self.control_change(CC_SNAPSHOT, n)

    def footswitch(self, fs: int, on: bool = True) -> None:
        """Emulate FS1-FS8 (CC 49-56)."""
        if not 1 <= fs <= 8:
            raise ValueError(f"footswitch out of range 1-8: {fs}")
        self.control_change(CC_FS_BASE + (fs - 1), 127 if on else 0)

    def tap_tempo(self) -> None:
        self.control_change(CC_TAP_TEMPO, 127)


def _winmm_open(port: str):
    """Open a ``winmm:<id>:<name>`` port and return the HMIDIOUT handle."""
    import ctypes
    from ctypes import wintypes

    match = re.match(r"winmm:(\d+):", port)
    if match is None:
        found = find_port(port)
        if found is None:
            raise MidiError(f"Windows MIDI port not found: {port}")
        match = re.match(r"winmm:(\d+):", found)
        port = found
    if match is None:
        raise MidiError(f"not a winmm port: {port}")
    device_id = int(match.group(1))
    winmm = ctypes.WinDLL("winmm")
    handle = wintypes.HANDLE()
    winmm.midiOutOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    winmm.midiOutOpen.restype = wintypes.UINT
    err = winmm.midiOutOpen(ctypes.byref(handle), device_id, None, None, 0)
    if err != 0:
        raise MidiError(f"midiOutOpen({device_id}) failed with code {err}")
    return handle
