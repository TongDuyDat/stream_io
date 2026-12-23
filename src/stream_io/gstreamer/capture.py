"""GStreamer capture: hardware H.264/H.265 decode + colour conversion in a child process.

The decode runs in ``helper.py`` under the system Python (which owns the ``gi`` bindings), so the app venv
needs no GStreamer bindings and the camera URL never appears in the process arguments. Frames arrive as owned,
writable BGR arrays. The decoder/converter are the first installed of ``qtic2vdec``/``qtivtransform`` (Qualcomm),
then ``avdec_h264``|``avdec_h265``/``videoconvert`` (CPU). Override with ``GST_DECODER`` (all codecs),
``GST_DECODER_H265``, ``GST_CONVERTER`` and ``GST_PYTHON`` (interpreter that owns ``gi``). The helper does not
inherit the app's ``LD_LIBRARY_PATH``/``PYTHON*``; set ``GST_LD_LIBRARY_PATH`` if its GStreamer needs extra library paths.
"""
import logging
import os
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from ..base import CaptureReader

logger = logging.getLogger(__name__)
_HELPER = Path(__file__).with_name("helper.py")
_HEADER = struct.Struct("<IIIfdd")
_TIMEOUT = 10.0
# The helper runs the *system* Python against system GStreamer. The app's library search paths (conda, pip CUDA)
# can shadow system libs (e.g. a newer libexpat -> "undefined symbol: XML_SetHashSalt16Bytes"), so they never leak in.
_APP_ONLY_ENV = ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV")


def _helper_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _APP_ONLY_ENV}
    if "GST_LD_LIBRARY_PATH" in env:  # opt-in for boards whose vendor GStreamer plugins live outside the default path
        env["LD_LIBRARY_PATH"] = env.pop("GST_LD_LIBRARY_PATH")
    return env


class GstCapture(CaptureReader[NDArray[np.uint8]]):
    def __init__(self, source: str) -> None:
        super().__init__()
        if not source or any(c in source for c in "\r\n\0") or not source.strip():
            raise RuntimeError("invalid source")  # one source per stdin line; never echo it (credentials)
        self._proc = None
        self._frame = None
        self._fd = None
        read_fd, write_fd = os.pipe()
        self._fd = read_fd
        try:
            try:
                self._proc = subprocess.Popen(
                    [os.getenv("GST_PYTHON", "/usr/bin/python3"), str(_HELPER), str(write_fd)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    pass_fds=(write_fd,), bufsize=0, env=_helper_env())
            finally:
                os.close(write_fd)
            self._proc.stdin.write(source.encode() + b"\n")
            self._proc.stdin.close()
            if not self.grab():
                raise RuntimeError("no decoded video frame")
        except BaseException:
            self.release()  # no leaked pipe fd or helper process on any failure
            raise
        self._pending, self._frame = self._frame, None

    def _read(self, size, deadline):
        buf = np.empty(size, np.uint8)
        view, got = memoryview(buf), 0
        while got < size:
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([self._fd], [], [], wait)[0]:
                return None
            n = os.readv(self._fd, [view[got:]])
            if n == 0:
                return None
            got += n
        return buf

    def isOpened(self) -> bool:
        return self._proc is not None

    def grab(self) -> bool:
        if self._proc is None:
            return False
        if getattr(self, "_pending", None) is not None:
            self._frame, self._pending = self._pending, None
            return True
        deadline = time.monotonic() + _TIMEOUT
        head = self._read(_HEADER.size, deadline)
        if head is None:
            self.release()
            return False
        width, height, stride, fps, pts_ms, self._ntp_ms = _HEADER.unpack(head.tobytes())
        data = self._read(stride * height, deadline)
        if data is None:
            self.release()
            return False
        rows = data.reshape(height, stride)
        self._frame = np.ascontiguousarray(rows[:, : width * 3].reshape(height, width, 3)) if stride != width * 3 \
            else rows.reshape(height, width, 3)
        self._width, self._height, self._fps = float(width), float(height), float(fps)
        # Stream pts lets the app see decoder backlog (wall clock minus pts grows); arrival time would hide it.
        self._pos_ms = pts_ms if pts_ms >= 0 else time.monotonic() * 1000
        return True

    def retrieve(self):
        return (True, self._frame) if self._frame is not None else (False, None)

    def set(self, prop: int, value: float) -> bool:
        return False

    def __del__(self) -> None:
        self.release()

    def release(self) -> None:
        self._frame = self._pending = None
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.kill()
            proc.wait()
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)


def open_capture(source):
    try:
        return GstCapture(source)
    except (OSError, RuntimeError) as exc:
        # Never log the source: it may carry credentials.
        logger.error("Cannot open gstreamer capture (%s)", type(exc).__name__)
    return None
