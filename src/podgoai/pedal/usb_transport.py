"""USB bulk transport layer for the POD Go vendor interface.

Implements device opening, vendor-specific interface claim, and the bulk
write/read helpers with the strict request->response pattern and the
"stale data drain" described in https://github.com/allansomensi/openhx
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import usb.core
import usb.util

from podgoai.diagnostics import event, operation

log = logging.getLogger(__name__)


def failure_kind(exc: BaseException) -> str:
    """Classify a USB failure so a log line can name the cause."""
    text = str(exc).lower()
    errno = getattr(exc, "errno", None)
    if errno == 13 or "access denied" in text or "insufficient permission" in text:
        return "interface held"
    if errno in (60, 110, 10060) or "timed out" in text or "timeout" in text:
        return "no answer"
    if "no line 6 device" in text:
        return "not found"
    return "other"


def usb_backend():
    """pyusb backend. On Windows, use the DLL shipped by libusb-package."""
    try:
        import libusb_package
    except ImportError:
        libusb_package = None
    if libusb_package is not None:
        backend = libusb_package.get_libusb1_backend()
        if backend is not None:
            return backend
    import usb.backend.libusb1 as libusb1
    return libusb1.get_backend()


def _backend_error(exc: Exception) -> TransportError:
    return TransportError(
        "No USB backend for pyusb. On Windows install libusb-package "
        "(included when you install PodgoAI on Windows). "
        f"Detail: {exc}"
    )

#: Line 6 Vendor ID.
VENDOR_ID = 0x0E41

#: Known PIDs of the Helix/HX family (reference). The POD Go PID is
#: autodetected: any device with VENDOR_ID that exposes a vendor-specific
#: interface with a pair of bulk endpoints is considered a candidate.
KNOWN_PRODUCT_IDS = {
    0x4247: "POD Go",
    0x4246: "HX Stomp",
    0x4253: "HX Stomp XL",
    0x5055: "HX Stomp (alt)",
}

USB_CLASS_VENDOR_SPECIFIC = 0xFF
EP_OUT = 0x01
EP_IN = 0x81

READ_BUFFER = 512
OP_TIMEOUT_MS = 2000
DRAIN_TIMEOUT_MS = 50


class TransportError(Exception):
    """Failure in the USB transport layer."""


@dataclass
class DeviceInfo:
    """USB identity and topology of the found device."""

    vendor_id: int
    product_id: int
    product_name: str
    interface: int
    ep_out: int
    ep_in: int
    bus: int = 0
    address: int = 0

    def __str__(self) -> str:
        return (
            f"{self.product_name} ({self.vendor_id:04x}:{self.product_id:04x}) "
            f"bus={self.bus} addr={self.address} "
            f"iface={self.interface} out={self.ep_out:#04x} in={self.ep_in:#04x}"
        )


def list_devices() -> list[DeviceInfo]:
    """Line 6 pedals with a vendor interface. Does not claim the device."""
    found = []
    for dev in _vendor_devices():
        endpoints = _find_vendor_interface(dev)
        if endpoints is None:
            continue
        interface, ep_out, ep_in = endpoints
        pid = int(dev.idProduct)
        found.append(
            DeviceInfo(
                vendor_id=VENDOR_ID,
                product_id=pid,
                product_name=KNOWN_PRODUCT_IDS.get(pid, "POD Go / Helix (unknown)"),
                interface=interface,
                ep_out=ep_out,
                ep_in=ep_in,
                bus=int(dev.bus),
                address=int(dev.address),
            )
        )
    return found


def _vendor_devices():
    backend = usb_backend()
    if backend is None:
        raise _backend_error(RuntimeError("libusb-1.0 was not found"))
    try:
        found = usb.core.find(find_all=True, idVendor=VENDOR_ID, backend=backend)
    except usb.core.NoBackendError as exc:
        raise _backend_error(exc) from exc
    except usb.core.USBError as exc:
        raise TransportError(
            "USB access denied while looking for the POD Go. Close POD Go Edit "
            f"and reconnect the pedal if it stays busy. ({exc})"
        ) from exc
    return found or []


def _find_vendor_interface(dev) -> tuple[int, int, int] | None:
    """Returns (interface, ep_out, ep_in) of the first vendor-specific interface
    with a bulk OUT and a bulk IN endpoint, or None if none found."""
    for cfg in dev:
        for intf in cfg:
            if intf.bInterfaceClass != USB_CLASS_VENDOR_SPECIFIC:
                continue
            ep_out = ep_in = None
            for ep in intf:
                is_bulk = usb.util.endpoint_type(ep.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK
                if not is_bulk:
                    continue
                if usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_OUT:
                    ep_out = ep.bEndpointAddress
                else:
                    ep_in = ep.bEndpointAddress
            if ep_out is not None and ep_in is not None:
                return intf.bInterfaceNumber, ep_out, ep_in
    return None


def _cleanup_open_attempt(dev, interface: int, *, release: bool, attach: bool):
    """Best-effort cleanup after a partial open; preserve every cleanup error."""
    errors = []
    if release:
        try:
            usb.util.release_interface(dev, interface)
        except Exception as exc:
            errors.append(("release_interface", exc))
    if attach:
        try:
            dev.attach_kernel_driver(interface)
        except Exception as exc:
            errors.append(("attach_kernel_driver", exc))
    try:
        usb.util.dispose_resources(dev)
    except Exception as exc:
        errors.append(("dispose_resources", exc))
    return errors


class UsbTransport:
    """Bulk connection to a POD Go / Helix device via its vendor interface."""

    def __init__(self) -> None:
        self._dev = None
        self._info: DeviceInfo | None = None
        self._detached_kernel = False
        self._lock = threading.Lock()

    @property
    def info(self) -> DeviceInfo | None:
        return self._info

    def open(self, bus: int | None = None, address: int | None = None) -> DeviceInfo:
        """Locates, opens and claims the device. Returns its DeviceInfo.

        Pass bus and address together to open one pedal when several are
        plugged in. Omit both to keep the previous single-device choice.
        """
        if self._dev is not None:
            self.close()
        self._info = None
        self._detached_kernel = False
        dev = self._locate(bus, address)
        if dev is None:
            where = ""
            if bus is not None or address is not None:
                where = f" at bus {bus} address {address}"
            log.error(
                "USB device not found pid=%s bus=%s address=%s vid=%#06x",
                os.getpid(), bus, address, VENDOR_ID,
            )
            raise TransportError(
                "No Line 6 device with a vendor interface found"
                f"{where} (VID {VENDOR_ID:#06x}). "
                "Is the POD Go connected and powered on?"
            )

        found = _find_vendor_interface(dev)
        if found is None:
            raise TransportError(
                "Line 6 device found but without a vendor interface with "
                "bulk endpoints; not editable via this protocol."
            )
        interface, ep_out, ep_in = found
        pid = dev.idProduct

        detached = False
        claim_attempted = False
        try:
            # Detach the kernel driver if it claimed the vendor interface.
            if dev.is_kernel_driver_active(interface):
                log.info("Detaching kernel driver from interface %d", interface)
                dev.detach_kernel_driver(interface)
                detached = True
        except (NotImplementedError, usb.core.USBError, OSError) as exc:
            log.debug("detach_kernel_driver no aplicable: %s", exc)

        try:
            try:
                dev.set_configuration(1)
            except usb.core.USBError as exc:
                # Continue only when readback proves configuration 1 is active.
                try:
                    active = dev.get_active_configuration()
                except (AttributeError, usb.core.USBError, OSError):
                    raise TransportError(
                        f"Could not select USB configuration 1: {exc}"
                    ) from exc
                if getattr(active, "bConfigurationValue", None) != 1:
                    raise TransportError(
                        f"USB configuration 1 is not active: {exc}"
                    ) from exc
                log.debug("set_configuration(1) failed; configuration 1 is active")

            # A failed claim can still leave a backend handle or partial claim.
            claim_attempted = True
            usb.util.claim_interface(dev, interface)
            # Clear endpoints that may be in a halt state.
            for ep in (ep_out, ep_in):
                try:
                    dev.clear_halt(ep)
                except usb.core.USBError as exc:
                    log.debug("clear_halt(%#x): %s", ep, exc)
        except usb.core.USBError as exc:
            cleanup_errors = _cleanup_open_attempt(
                dev, interface, release=claim_attempted, attach=detached
            )
            for stage, cleanup_error in cleanup_errors:
                log.error("USB open cleanup failed stage=%s: %s", stage, cleanup_error)
            self._info = None
            self._detached_kernel = False
            raise TransportError(
                "Could not claim the POD Go vendor interface. Close POD Go Edit "
                "if it is open — only one program can hold that USB interface. "
                f"On Windows, interface MI_00 must use the WinUSB driver. ({exc})"
            ) from exc
        except Exception:
            cleanup_errors = _cleanup_open_attempt(
                dev, interface, release=claim_attempted, attach=detached
            )
            for stage, cleanup_error in cleanup_errors:
                log.error("USB open cleanup failed stage=%s: %s", stage, cleanup_error)
            self._dev = None
            self._info = None
            self._detached_kernel = False
            raise

        self._dev = dev
        self._detached_kernel = detached
        self._info = DeviceInfo(
            vendor_id=VENDOR_ID,
            product_id=pid,
            product_name=KNOWN_PRODUCT_IDS.get(pid, "POD Go / Helix (unknown)"),
            interface=interface,
            ep_out=ep_out,
            ep_in=ep_in,
            bus=int(dev.bus),
            address=int(dev.address),
        )
        log.info("Device opened: %s pid=%s", self._info, os.getpid())
        return self._info

    def _locate(self, bus: int | None = None, address: int | None = None):
        # Prefer known PIDs; otherwise, any Line 6 with a vendor interface.
        devices = list(_vendor_devices())
        if bus is not None or address is not None:
            if bus is None or address is None:
                raise TransportError("pass both bus and address to choose a pedal")
            for dev in devices:
                if int(dev.bus) == int(bus) and int(dev.address) == int(address):
                    if _find_vendor_interface(dev) is not None:
                        return dev
            return None
        candidates = [dev for dev in devices if _find_vendor_interface(dev) is not None]
        if len(candidates) > 1:
            raise TransportError(
                "Multiple Line 6 devices found; pass both bus and address to choose one. "
                "Automatic first-device selection is disabled."
            )
        return candidates[0] if candidates else None

    def drain(self, timeout_ms: int = DRAIN_TIMEOUT_MS) -> int:
        """Drains residual IN data from a previous improperly closed session.

        Reads with a short timeout until the read fails with a timeout. Returns
        the number of drained packets.
        """
        drained = 0
        while True:
            try:
                self._dev.read(self._info.ep_in, READ_BUFFER, timeout=timeout_ms)
                drained += 1
            except usb.core.USBError:
                break
        if drained:
            log.debug("drained %d residual packets", drained)
        return drained

    def write(self, data: bytes, timeout_ms: int = OP_TIMEOUT_MS) -> int:
        """Writes a packet to the bulk OUT endpoint."""
        with operation("send", timeout_ms=timeout_ms, size_bytes=len(data)):
            try:
                return self._dev.write(self._info.ep_out, data, timeout=timeout_ms)
            except usb.core.USBError as exc:
                raise TransportError(f"bulk write failure: {exc}") from exc

    def read(self, timeout_ms: int = OP_TIMEOUT_MS) -> bytes:
        """Reads a packet from the bulk IN endpoint."""
        with operation("recv", timeout_ms=timeout_ms):
            try:
                arr = self._dev.read(self._info.ep_in, READ_BUFFER, timeout=timeout_ms)
                return bytes(arr)
            except usb.core.USBError as exc:
                raise TransportError(f"bulk read failure: {exc}") from exc

    def request(self, data: bytes, timeout_ms: int = OP_TIMEOUT_MS) -> bytes:
        """CHANNEL-FILTERED request->response pattern.

        The IN EP is shared by the three logical channels (read 0x03EF,
        write 0x03ED, keepalive 0x03F0) and the device pushes unsolicited
        packets (e.g. keepalives from the write channel once opened). The
        legitimate response mirrors the request's src/dst:
        IN[4:8] == OUT[6:8] + OUT[4:6]. Packets from other channels are
        discarded until it is found or the timeout expires.
        """
        expected = data[6:8] + data[4:6] if len(data) >= 8 else b""
        with self._lock, operation("request", timeout_ms=timeout_ms):
            self.write(data, timeout_ms)
            deadline = time.monotonic() + timeout_ms / 1000.0
            while True:
                remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
                resp = self.read(remaining_ms)
                if len(resp) < 16:
                    event("partial")
                    log.debug("Ignoring short USB response (%d bytes)", len(resp))
                elif expected and resp[4:8] != expected:
                    event("mismatch")
                elif len(data) >= 12 and resp[11] == 0x10 and data[11] != 0x10:
                    event("control")
                    log.debug("Ignoring unsolicited keepalive on requested channel")
                else:
                    return resp
                log.debug(
                    "request: descartado paquete de canal %s (esperaba %s)",
                    resp[4:8].hex(), expected.hex(),
                )
                if time.monotonic() >= deadline:
                    raise TransportError(
                        f"no response from channel {expected.hex()} within {timeout_ms} ms "
                        "(solo llegaron paquetes de otros canales)"
                    )

    def close(self) -> None:
        if self._dev is None:
            self._info = None
            self._detached_kernel = False
            return
        dev = self._dev
        info = self._info
        errors = []
        if info is not None:
            try:
                usb.util.release_interface(dev, info.interface)
            except Exception as exc:
                errors.append(("release_interface", exc))
            if self._detached_kernel:
                try:
                    dev.attach_kernel_driver(info.interface)
                except Exception as exc:
                    errors.append(("attach_kernel_driver", exc))
        try:
            usb.util.dispose_resources(dev)
        except Exception as exc:
            errors.append(("dispose_resources", exc))
        finally:
            self._dev = None
            self._info = None
            self._detached_kernel = False
        if errors:
            summary = "; ".join(f"{stage}: {exc}" for stage, exc in errors)
            log.error("USB close incomplete: %s", summary)
            raise TransportError(f"USB close incomplete: {summary}") from errors[0][1]
        log.info("Device closed")

    @property
    def lock(self) -> threading.Lock:
        return self._lock

    def try_read_notification(self, timeout_ms: int = 50) -> bytes | None:
        """Non-blocking read from IN endpoint.

        Returns raw packet data if the lock could be acquired (no Worker
        in progress) and data was available. Returns None if the lock is
        held or no data arrived within timeout_ms.
        """
        if self._dev is None:
            return None
        if not self._lock.acquire(blocking=False):
            return None
        try:
            arr = self._dev.read(self._info.ep_in, READ_BUFFER, timeout=timeout_ms)
            return bytes(arr)
        except usb.core.USBError as exc:
            if "timeout" not in str(exc).lower():
                log.warning("try_read_notification: %s", exc)
            return None
        finally:
            self._lock.release()

    def __enter__(self) -> "UsbTransport":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
