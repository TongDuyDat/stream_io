"""Video capture via OpenCV, FFmpeg, and DeepStream."""

from .capture import CAPTURE_BACKENDS as CAPTURE_BACKENDS
from .capture import normalize_video_source as normalize_video_source
from .capture import open_video_capture as open_video_capture
from .deepstream import DeepStreamCapture as DeepStreamCapture
from .deepstream import DeepStreamUnavailableError as DeepStreamUnavailableError
from .ffmpeg import FFmpegCapture as FFmpegCapture
from .gstreamer import GstCapture as GstCapture
from .timeline import CAP_PROP_NTP_MSEC as CAP_PROP_NTP_MSEC
from .deepstream import NvmmFrame as NvmmFrame
