"""`auto` tries deepstream, ffmpeg_nvdec, gstreamer, ffmpeg, cv2 in that order and keeps the first that opens."""
import pytest

from stream_io import capture


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(capture, "_unreachable", lambda src: False)
    return seen


def _fake(seen, working):
    def _open(mode, src, gpu_frames):
        seen.append(mode)
        return object() if mode in working else None
    return _open


def test_auto_prefers_dedicated_framework_then_gpu_then_software(monkeypatch, calls):
    monkeypatch.setattr(capture, "_open", _fake(calls, {"deepstream", "gstreamer", "cv2"}))
    cap, _ = capture.open_video_capture("rtsp://h/x", "auto")
    assert cap is not None and calls == ["deepstream"]

    calls.clear()
    monkeypatch.setattr(capture, "_open", _fake(calls, {"gstreamer", "ffmpeg", "cv2"}))
    capture.open_video_capture("rtsp://h/x", "auto")
    assert calls == ["deepstream", "ffmpeg_nvdec", "gstreamer"]

    calls.clear()
    monkeypatch.setattr(capture, "_open", _fake(calls, {"cv2"}))
    cap, _ = capture.open_video_capture("rtsp://h/x", "auto")
    assert cap is not None and calls == list(capture.AUTO_ORDER)


def test_auto_returns_none_when_every_backend_fails(monkeypatch, calls):
    monkeypatch.setattr(capture, "_open", _fake(calls, set()))
    assert capture.open_video_capture("rtsp://h/x", "auto") == (None, "rtsp://h/x")
    assert calls == list(capture.AUTO_ORDER)


def test_unreachable_source_skips_every_backend(monkeypatch, calls):
    monkeypatch.setattr(capture, "_open", _fake(calls, {"cv2"}))
    monkeypatch.setattr(capture, "_unreachable", lambda src: True)
    assert capture.open_video_capture("rtsp://h/x", "auto")[0] is None and calls == []


def test_explicit_backend_never_falls_back(monkeypatch, calls):
    monkeypatch.setattr(capture, "_open", _fake(calls, {"cv2"}))
    assert capture.open_video_capture("rtsp://h/x", "gstreamer")[0] is None
    assert calls == ["gstreamer"]


def test_probe_ignores_files_and_closed_ports():
    assert capture._unreachable("/tmp/video.mp4") is False
    assert capture._unreachable("rtsp://127.0.0.1:1/x") is True
    assert capture._unreachable("rtsp://host:notaport/x") is False
