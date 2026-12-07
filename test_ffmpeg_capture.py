"""Synthetic file coverage; no network or camera fixtures."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from tcamera_stream_io import open_video_capture

av = pytest.importorskip("av", minversion="17.0.1")
WIDTH, HEIGHT = 194, 160  # NVDEC HEVC needs at least 144 rows; keep a padded BGR stride.


def write_video(path: Path, codec: str) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=25)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.pix_fmt = "yuv420p"
        if codec == "libx265":
            stream.options = {"x265-params": "pools=1:frame-threads=1:log-level=error"}
        for channel in (2, 1, 0):
            bgr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            bgr[:, :, channel] = 250
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
@pytest.mark.parametrize("backend", ["ffmpeg", "ffmpeg_nvdec"])
def test_capture_keeps_color_pts_and_rewinds(tmp_path, codec, backend):
    if backend == "ffmpeg_nvdec":
        from av.codec.hwaccel import HWAccel, hwdevices_available

        if "cuda" not in hwdevices_available():
            pytest.skip("PyAV/FFmpeg has no CUDA support")
        # Probe the driver/device, not the stream: decode failures must fail the test.
        try:
            HWAccel("cuda", allow_software_fallback=False).create(av.Codec("h264", "r"))
        except (av.FFmpegError, NotImplementedError) as exc:
            pytest.skip(f"CUDA decoder unavailable: {type(exc).__name__}")
    path = tmp_path / "frames.mkv"
    write_video(path, codec)
    cap, _ = open_video_capture(str(path), backend)
    assert cap is not None and cap.isOpened()
    try:
        assert cap.get(cv2.CAP_PROP_FPS) == 25
        assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == WIDTH
        assert cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == HEIGHT
        first = None
        for i, channel in enumerate((2, 1, 0)):
            assert cap.grab()
            assert cap.get(cv2.CAP_PROP_POS_MSEC) == pytest.approx(i * 40.0)
            ok, frame = cap.retrieve()
            assert ok and frame.shape == (HEIGHT, WIDTH, 3) and frame.dtype == np.uint8
            assert frame.flags.c_contiguous and frame.flags.writeable
            assert frame[24, 33, channel] > 220 and frame[24, 33].sum() < 265
            if i == 0:
                first = frame
        assert cap.read() == (False, None)
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
        assert ok and frame[24, 33, 2] > 220
    finally:
        cap.release()
        cap.release()
    assert not cap.isOpened()
    assert first is not None and first[24, 33, 2] > 220


def test_nvdec_rejects_software_frame_and_closes(monkeypatch, caplog):
    container = Mock()
    codec = SimpleNamespace(name="hevc", is_hwaccel=True)
    container.streams.video = [SimpleNamespace(codec_context=codec)]
    container.decode.return_value = iter([SimpleNamespace(format=SimpleNamespace(name="yuv420p"))])
    opener = Mock(return_value=container)
    monkeypatch.setattr(av, "open", opener)
    assert open_video_capture("rtsp://user:secret@example.invalid/video", "ffmpeg_nvdec")[0] is None
    assert opener.call_args.kwargs["options"] == {"rtsp_transport": "tcp"}
    container.close.assert_called_once()
    assert "refused a software-decoded frame" in caplog.text
    assert "secret" not in caplog.text


def test_ffmpeg_modes_reject_webcam_index():
    for mode in ("ffmpeg", "ffmpeg_nvdec"):
        assert open_video_capture("0", mode) == (None, 0)
