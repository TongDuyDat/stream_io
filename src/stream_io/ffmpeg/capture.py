"""FFmpeg capture via PyAV, with optional strict NVIDIA hardware decoding."""
import logging
import struct
import threading
import time
from collections import deque
from urllib.parse import urlsplit

import cv2
import numpy as np
from numpy.typing import NDArray

from ..base import CaptureReader
from ..timeline import PtsClock

logger = logging.getLogger(__name__)
# Live data the consumer cannot keep up with is dropped (back to the newest keyframe) instead of queueing in TCP,
# where it would show up as seconds of delay. Without any keyframe to jump to, drop everything after the hard limit.
MAX_BACKLOG_SECS = 1.0
HARD_BACKLOG_SECS = 5.0
READ_TIMEOUT_SECS = 10.0


class FFmpegCapture(CaptureReader[NDArray[np.uint8]]):
    """Open RTSP or a video file, returning owned, writable BGR frames in RAM."""

    def __init__(self, source: str, *, nvdec: bool = False) -> None:
        import av
        from av.codec.hwaccel import HWAccel
        super().__init__()

        scheme = urlsplit(source).scheme.lower()
        self._seekable = scheme in ("", "file")
        self._error = av.FFmpegError
        self._nvdec = nvdec
        self._container = None
        self._frames = None
        self._frame = self._pending = None
        self._reader = None
        self._queue = deque()  # (arrival time, packet) not yet decoded; live sources only
        self._cond = threading.Condition()
        self._stopped = self._flush = self._need_key = False
        options = {"rtsp_transport": "tcp"} if scheme in ("rtsp", "rtsps") else None
        # Do not reuse PyTorch's primary CUDA context with different context flags.
        hwaccel = HWAccel(
            "cuda", allow_software_fallback=False, options={"primary_ctx": "0"}, is_hw_owned=True,
        ) if nvdec else None
        try:
            self._container = av.open(source, options=options, timeout=(READ_TIMEOUT_SECS, READ_TIMEOUT_SECS), hwaccel=hwaccel)
            if not self._container.streams.video:
                raise RuntimeError("no video stream")
            self._stream = self._container.streams.video[0]
            self._clock = PtsClock(float(self._stream.time_base or 0) * 1000)
            codec = self._stream.codec_context
            if nvdec and (codec.name not in ("h264", "hevc") or not codec.is_hwaccel):
                raise RuntimeError("NVDEC requires CUDA decoding of H.264 or HEVC")
            if self._seekable:
                self._frames = self._container.decode(self._stream)
            else:
                self._reader = threading.Thread(target=self._demux, args=(self._container,), daemon=True)
                self._reader.start()
                self._frames = self._decode_live()
            if not self.grab():
                raise RuntimeError("no decoded video frame")
            # Verify format conversion too, and retain the first frame for the caller.
            ok, self._pending = self.retrieve()
            if not ok:
                raise RuntimeError("cannot convert the first frame to BGR")
        except av.FFmpegError as exc:
            self.release()
            raise RuntimeError(f"FFmpeg could not open the input ({type(exc).__name__})") from None
        except Exception:
            self.release()
            raise

    def _demux(self, container) -> None:
        """Drain the socket at network speed; this thread owns the container and closes it."""
        try:
            for packet in container.demux(self._stream):
                if packet.size == 0:
                    continue
                with self._cond:
                    if self._stopped:
                        break
                    self._queue.append((time.monotonic(), packet))
                    self._skip_stale()
                    self._cond.notify()
        except self._error as exc:
            logger.warning("FFmpeg read failed (%s)", type(exc).__name__)
        finally:
            with self._cond:
                self._stopped = True
                self._cond.notify_all()
            try:
                container.close()
            except self._error:
                pass

    def _skip_stale(self) -> None:
        """Caller holds the lock."""
        if not self._queue or time.monotonic() - self._queue[0][0] <= MAX_BACKLOG_SECS:
            return
        keys = [i for i, (_, packet) in enumerate(self._queue) if packet.is_keyframe]
        if keys:
            cut = keys[-1]
        elif time.monotonic() - self._queue[0][0] > HARD_BACKLOG_SECS:
            cut, self._need_key = len(self._queue), True
        else:
            return
        for _ in range(cut):
            self._queue.popleft()
        self._flush = self._flush or cut > 0

    def _next_packet(self):
        deadline = time.monotonic() + READ_TIMEOUT_SECS
        with self._cond:
            while True:
                self._skip_stale()
                while self._queue:
                    packet = self._queue.popleft()[1]
                    if not self._need_key or packet.is_keyframe:
                        self._need_key = False
                        flush, self._flush = self._flush, False
                        break
                else:
                    left = deadline - time.monotonic()
                    if self._stopped or left <= 0:
                        return None
                    self._cond.wait(left)
                    continue
                break
        if flush:
            self._stream.codec_context.flush_buffers()
        return packet

    def _decode_live(self):
        while (packet := self._next_packet()) is not None:
            if packet.pts is not None and packet.has_sidedata("prft"):
                # AVProducerReferenceTime.wallclock (us): FFmpeg's camera time from RTCP sender reports.
                self._clock.add(packet.pts, struct.unpack_from("<q", bytes(packet.get_sidedata("prft")))[0] / 1000)
            yield from packet.decode()

    def isOpened(self) -> bool:
        return self._container is not None

    def grab(self) -> bool:
        if self._frames is None:
            return False
        if self._pending is not None:
            self._frame, self._pending = self._pending, None
            return True
        self._frame = None
        try:
            frame = next(self._frames, None)
        except self._error as exc:
            logger.warning("FFmpeg decode failed (%s)", type(exc).__name__)
            self.release()
            return False
        if frame is None:
            return False
        if self._nvdec and frame.format.name != "cuda":
            logger.error("FFmpeg NVDEC refused a software-decoded frame")
            self.release()
            return False
        self._frame = frame
        self._width, self._height = frame.width, frame.height
        self._fps = float(self._stream.average_rate or 0)
        time_base = frame.time_base or self._stream.time_base
        self._pos_ms = float(frame.pts * time_base * 1000) if frame.pts is not None and time_base else 0.0
        self._ntp_ms = self._clock.camera_ms(frame.pts)
        return True

    def retrieve(self) -> tuple[bool, NDArray[np.uint8] | None]:
        if self._frame is None:
            return False, None
        if isinstance(self._frame, np.ndarray):
            return True, self._frame
        try:
            return True, np.ascontiguousarray(self._frame.to_ndarray(format="bgr24"))
        except self._error as exc:
            logger.warning("FFmpeg BGR conversion failed (%s)", type(exc).__name__)
            self.release()
            return False, None

    def set(self, prop: int, value: float) -> bool:
        if prop != cv2.CAP_PROP_POS_FRAMES or value != 0 or self._container is None or not self._seekable:
            return False
        self._frames = self._frame = self._pending = None
        try:
            self._container.seek(self._stream.start_time or 0, stream=self._stream)
        except self._error as exc:
            logger.warning("FFmpeg rewind failed (%s)", type(exc).__name__)
            self.release()
            return False
        self._pos_ms = self._ntp_ms = 0.0
        self._frames = self._container.decode(self._stream)
        return True

    def release(self) -> None:
        self._frames = self._frame = self._pending = None
        container, self._container = self._container, None
        if container is None:
            return
        if self._reader is None:
            container.close()
        else:  # closing under the demux thread would crash FFmpeg; it closes the handle when it stops
            with self._cond:
                self._stopped = True
                self._cond.notify_all()
            self._reader.join(1.0)  # a reader stuck in a dead socket finishes on its own read timeout


def open_capture(source: str, *, nvdec: bool = False) -> FFmpegCapture | None:
    try:
        return FFmpegCapture(source, nvdec=nvdec)
    except ImportError:
        logger.error("FFmpeg capture requires PyAV: install stream-io[ffmpeg]")
    except (OSError, RuntimeError, ValueError) as exc:
        # FFmpeg errors may contain the input URL and its credentials.
        mode = "ffmpeg_nvdec" if nvdec else "ffmpeg"
        logger.error("Cannot open %s capture (%s)", mode, type(exc).__name__)
    return None
