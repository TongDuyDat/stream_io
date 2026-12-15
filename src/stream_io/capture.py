"""Capture backend dispatch, independent of the calling application's settings."""

import logging

import cv2

from . import ffmpeg, gstreamer, opencv
from .deepstream import DeepStreamCapture, DeepStreamUnavailableError

logger = logging.getLogger(__name__)
CAPTURE_BACKENDS = ("auto", "deepstream", "cv2", "ffmpeg", "ffmpeg_nvdec", "gstreamer")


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
    if mode in ("ffmpeg", "ffmpeg_nvdec"):
        if isinstance(src, int):
            logger.error("FFmpeg capture requires a URL or file; use cv2 for webcam indices")
            return None, src
        return ffmpeg.open_capture(src, nvdec=mode == "ffmpeg_nvdec"), src
    if mode == "gstreamer":
        if isinstance(src, int):
            logger.error("GStreamer capture requires a URL or file; use cv2 for webcam indices")
            return None, src
        return gstreamer.open_capture(src), src
    if isinstance(src, int) or mode == "cv2":
        return opencv.open_capture(src), src

    try:
        cap = DeepStreamCapture(src, gpu_frames=gpu_frames)
    except DeepStreamUnavailableError as exc:
        if mode == "deepstream":
            logger.error("DeepStream unavailable: %s", exc)
            return None, src
        logger.warning("DeepStream unavailable (%s), falling back to cv2.VideoCapture", exc)
        cap = opencv.open_capture(src)
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.error("Cannot open DeepStream capture: %s", exc)
        return None, src
    return cap, src
