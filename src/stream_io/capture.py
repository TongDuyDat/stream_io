"""Capture backend dispatch, independent of the calling application's settings."""

import logging
import socket
from urllib.parse import urlsplit

import cv2

from . import ffmpeg, gstreamer, opencv
from .deepstream import DeepStreamCapture, DeepStreamUnavailableError

logger = logging.getLogger(__name__)
CAPTURE_BACKENDS = ("auto", "deepstream", "cv2", "ffmpeg", "ffmpeg_nvdec", "gstreamer")
# `auto` tries these in order and keeps the first that opens: dedicated framework, GPU decode, GStreamer, then software.
AUTO_ORDER = ("deepstream", "ffmpeg_nvdec", "gstreamer", "ffmpeg", "cv2")
_DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "rtmp": 1935, "http": 80, "https": 443}


def normalize_video_source(source: str | int | None) -> str | int | None:
    """Normalize RTSP / webcam / file path for the capture backend."""
    if source is None:
        return None
    if isinstance(source, str) and source.isdigit():
        return int(source)
    if isinstance(source, str):
        return source.strip()
    return source


def open_video_capture(
    source: str | int | None, backend: str = "auto", *, gpu_frames: bool = False,
) -> tuple[cv2.VideoCapture | DeepStreamCapture | ffmpeg.FFmpegCapture | gstreamer.GstCapture | None, str | int | None]:
    """Return (capture or None, normalized source). Pass backend and GPU policy explicitly."""
    src = normalize_video_source(source)
    if src is None:
        return None, None

    mode = str(backend or "auto").strip().lower()
    if mode not in CAPTURE_BACKENDS:
        logger.warning("Unknown capture_backend %r, using 'auto'", backend)
        mode = "auto"
    if isinstance(src, int):
        if mode in ("ffmpeg", "ffmpeg_nvdec", "gstreamer"):
            logger.error("%s capture requires a URL or file; use cv2 for webcam indices", mode)
            return None, src
        return opencv.open_capture(src), src
    if mode != "auto":
        return _open(mode, src, gpu_frames), src
    if _unreachable(src):
        logger.error("Source unreachable (TCP connect failed); not trying any backend")
        return None, src
    for name in AUTO_ORDER:
        cap = _open(name, src, gpu_frames)
        if cap is not None:
            logger.info("auto capture backend: %s", name)
            return cap, src
        logger.info("auto capture backend %s not usable, trying the next", name)
    return None, src

def _open(mode: str, src: str, gpu_frames: bool):
    """Open one backend; None when it cannot (missing runtime, unsupported codec, unreachable source)."""
    if mode in ("ffmpeg", "ffmpeg_nvdec"):
        return ffmpeg.open_capture(src, nvdec=mode == "ffmpeg_nvdec")
    if mode == "gstreamer":
        return gstreamer.open_capture(src)
    if mode == "cv2":
        return opencv.open_capture(src)
    try:
        return DeepStreamCapture(src, gpu_frames=gpu_frames)
    except DeepStreamUnavailableError as exc:
        logger.warning("DeepStream unavailable: %s", exc)
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.error("Cannot open DeepStream capture: %s", exc)
    return None

def _unreachable(src: str) -> bool:
    """Cheap TCP probe so a dead camera costs 3 s instead of every backend's own timeout."""
    try:
        url = urlsplit(src)
        port = url.port or _DEFAULT_PORTS.get(url.scheme)
    except ValueError:
        return False
    if not url.hostname or port is None:
        return False
    try:
        socket.create_connection((url.hostname, port), timeout=3).close()
    except OSError:
        return True
    return False
