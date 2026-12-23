"""DeepStream NVDEC capture, optionally retaining RGBA frames in NVMM."""
import logging
from pathlib import Path
import threading

import cv2
import numpy as np
from numpy.typing import NDArray

from ..base import CaptureReader
from ..timeline import RtcpClock
from .errors import DeepStreamUnavailableError
from .nvmm import NvmmFrame, load_nvmm_reader


logger = logging.getLogger(__name__)
_gst_lock = threading.Lock()

def _load_gst():
    # Import lazily: webcam capture and unit tests do not require DeepStream.
    try:
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
    except (ImportError, ValueError) as exc:
        raise DeepStreamUnavailableError(
            "DeepStream requires PyGObject/GStreamer (python3-gi, python3-gst-1.0) "
            "in the active Python environment. Install the native DeepStream runtime with "
            "setup_runtime.sh install deepstream, or select another capture backend."
        ) from exc
    with _gst_lock:
        Gst.init(None)
    return Gst, GstVideo


class DeepStreamCapture(CaptureReader[NDArray[np.uint8] | NvmmFrame]):
    """Single capture-thread owner; bounded pulls, no software-decoder fallback."""

    def __init__(self, source: str, *, gpu_frames: bool = False) -> None:
        super().__init__()
        self.Gst, self.GstVideo = _load_gst()
        self._surface_gpu = load_nvmm_reader() if gpu_frames else None
        Gst = self.Gst
        self._pipeline = None
        self._sample = None
        self._pending = None
        self._error = None
        self._opened = False
        self._clock = None
        self._is_file = "://" not in source or source.startswith("file://")
        uri = Path(source).resolve().as_uri() if "://" not in source else source
        try:
            for plugin in ("uridecodebin", "nvv4l2decoder", "nvvideoconvert", "appsink"):
                if Gst.ElementFactory.find(plugin) is None:
                    raise DeepStreamUnavailableError(f"Missing GStreamer plugin: {plugin}; use the DeepStream runtime.")
            self._pipeline = Gst.Pipeline.new(None)
            self._bus = self._pipeline.get_bus()
            decode = Gst.ElementFactory.make("uridecodebin", None)
            convert = Gst.ElementFactory.make("nvvideoconvert", None)
            self._sink = Gst.ElementFactory.make("appsink", None)
            decode.set_property("uri", uri)
            decode.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM)"))
            decode.set_property("expose-all-streams", False)
            decode.connect("autoplug-select", self._select_decoder)
            decode.connect("source-setup", self._configure_source)
            decode.connect("pad-added", self._link_video, convert)
            convert.set_property("compute-hw", 1)
            format_caps = "video/x-raw,format=BGR"
            if self._surface_gpu is not None:
                convert.set_property("gpu-id", 0)
                convert.set_property("nvbuf-memory-type", 2)  # CUDA device memory on dGPU
                # Queue (2), consumer, capture thread, appsink and producer can each hold a buffer.
                convert.set_property("output-buffers", 6)
                format_caps = "video/x-raw(memory:NVMM),format=RGBA"
            self._sink.set_property("caps", Gst.Caps.from_string(format_caps))
            self._sink.set_property("max-buffers", 1)
            self._sink.set_property("drop", not self._is_file)
            self._sink.set_property("sync", False)
            self._sink.set_property("enable-last-sample", False)
            self._sink.set_property("wait-on-eos", False)
            for element in (decode, convert, self._sink):
                self._pipeline.add(element)
            if not convert.link(self._sink):
                raise DeepStreamUnavailableError("Cannot link DeepStream converter to appsink.")
            if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                self._check_error()
                raise DeepStreamUnavailableError("DeepStream pipeline failed to start.")
            self._opened = True
            # A real decoded sample proves both connectivity and codec support.
            self._pending = self._pull_sample()
            if self._pending is None:
                raise RuntimeError("DeepStream produced no video within 10 seconds (or empty input).")
            self._update_info(self._pending)
            if self._surface_gpu is not None:
                try:
                    with self._nvmm_frame(self._pending).rgba():
                        pass  # Validate interop before accepting the capture.
                except (RuntimeError, TypeError, ValueError) as exc:
                    raise DeepStreamUnavailableError(f"Cannot access the CUDA NVMM surface: {exc}") from exc
        except Exception:
            self.release()
            raise

    @staticmethod
    def _select_decoder(_decode, _pad, _caps, factory):
        # GstAutoplugSelectResult: TRY=0, SKIP=2; no introspected enum in Gst.
        if "Decoder" in (factory.get_metadata("klass") or "") and factory.get_name() != "nvv4l2decoder":
            return 2
        return 0

    def _configure_source(self, _decode, source):
        if source.get_factory().get_name() == "rtspsrc":
            self._clock = RtcpClock(self.Gst, source)
            source.set_property("protocols", 4)  # TCP; same transport on reconnect.
            source.set_property("tcp-timeout", 10_000_000)
            source.set_property("latency", 200)
            source.set_property("drop-on-latency", True)

    def _link_video(self, _decode, pad, convert):
        caps = pad.get_current_caps()
        if caps is None or not caps.get_structure(0).get_name().startswith("video/"):
            return
        if not caps.get_features(0).contains("memory:NVMM"):
            self._error = "DeepStream refused a non-NVMM video stream (no NVDEC output)."
            return
        sink_pad = convert.get_static_pad("sink")
        if not sink_pad.is_linked() and pad.link(sink_pad) != self.Gst.PadLinkReturn.OK:
            self._error = "Cannot link NVDEC output to DeepStream converter."

    def _check_error(self):
        if self._error:
            raise DeepStreamUnavailableError(self._error)
        message = self._bus.pop_filtered(self.Gst.MessageType.ERROR)
        if message is not None:
            error, _debug = message.parse_error()
            # Gst error/debug strings can contain camera URLs and credentials.
            raise RuntimeError(f"DeepStream pipeline error ({error.domain}, code {error.code}).")

    def _pull_sample(self):
        self._check_error()
        sample = self._sink.emit("try-pull-sample", 10 * self.Gst.SECOND)
        self._check_error()
        return sample

    def _update_info(self, sample):
        info = self.GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        self._width, self._height = info.width, info.height
        self._fps = info.fps_n / info.fps_d if info.fps_d else 0.0
        pts = sample.get_buffer().pts
        known = pts != self.Gst.CLOCK_TIME_NONE
        self._pos_ms = pts / self.Gst.MSECOND if known else 0.0
        self._ntp_ms = self._clock.camera_ms(pts) if self._clock is not None and known else 0.0
        return info

    def isOpened(self):
        return self._opened

    def grab(self):
        self._sample = None
        if not self._opened:
            return False
        if self._pending is not None:
            self._sample, self._pending = self._pending, None
        else:
            try:
                self._sample = self._pull_sample()
            except RuntimeError as exc:
                logger.warning("DeepStream capture failed: %s", exc)
                self.release()
                return False
        if self._sample is None:
            return False
        self._update_info(self._sample)
        return True

    def _nvmm_frame(self, sample):
        assert self._surface_gpu is not None
        caps = sample.get_caps()
        if not caps.get_features(0).contains("memory:NVMM") or caps.get_structure(0).get_string("format") != "RGBA":
            raise DeepStreamUnavailableError("GPU motion requires RGBA NVMM output.")
        return NvmmFrame(sample, self._surface_gpu, int(self._width), int(self._height))

    def retrieve(self) -> tuple[bool, NDArray[np.uint8] | NvmmFrame | None]:
        if self._sample is None:
            return False, None
        if self._surface_gpu is not None:
            return True, self._nvmm_frame(self._sample)
        info = self.GstVideo.VideoInfo.new_from_caps(self._sample.get_caps())
        buffer = self._sample.get_buffer()
        mapped, view = buffer.map(self.Gst.MapFlags.READ)
        if not mapped:
            raise RuntimeError("Cannot map DeepStream BGR output.")
        try:
            meta = self.GstVideo.buffer_get_video_meta(buffer)
            stride = meta.stride[0] if meta else info.stride[0]
            offset = meta.offset[0] if meta else info.offset[0]
            # Own the pixels before unmapping/recycling GstBuffer on the capture thread.
            frame = np.ndarray(
                (info.height, info.width, 3), dtype=np.uint8, buffer=view.data,
                offset=offset, strides=(stride, 3, 1),
            ).copy()
        finally:
            buffer.unmap(view)
        return True, frame

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES or value != 0 or not self._opened or not self._is_file:
            return False
        assert self._pipeline is not None
        self._sample = self._pending = None
        self._pos_ms = 0.0
        return self._pipeline.seek_simple(
            self.Gst.Format.TIME, self.Gst.SeekFlags.FLUSH | self.Gst.SeekFlags.KEY_UNIT, 0,
        )

    def release(self):
        self._opened = False
        self._sample = self._pending = None
        if self._pipeline is not None:
            self._pipeline.set_state(self.Gst.State.NULL)
            self._pipeline = None
