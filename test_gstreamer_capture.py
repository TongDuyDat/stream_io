"""GStreamer backend: failure paths never leak fds or helper processes; decode needs system gi."""
import os
import shutil
import subprocess

import pytest

from stream_io import open_video_capture

def _fds():
    return len(os.listdir("/proc/self/fd"))

@pytest.mark.parametrize("py", ["/nonexistent/python", "/bin/false"])
def test_failed_open_leaks_nothing(monkeypatch, py):
    monkeypatch.setenv("GST_PYTHON", py)
    before = _fds()
    for _ in range(5):
        assert open_video_capture("/tmp/x.mp4", "gstreamer")[0] is None
    assert _fds() == before

def test_missing_file_returns_none(tmp_path):
    assert open_video_capture(str(tmp_path / "nope.mp4"), "gstreamer")[0] is None

def test_decodes_h264_file(tmp_path, monkeypatch):
    if not shutil.which("gst-launch-1.0") or subprocess.run(
            ["/usr/bin/python3", "-c", "import gi"], capture_output=True).returncode:
        pytest.skip("system GStreamer + gi not available")
    path = tmp_path / "v.mp4"
    subprocess.run(["gst-launch-1.0", "-q", "videotestsrc", "num-buffers=10", "!",
                    "video/x-raw,width=320,height=240", "!", "x264enc", "!", "h264parse", "!", "mp4mux", "!",
                    "filesink", f"location={path}"], check=True)
    monkeypatch.setenv("GST_DECODER", "avdec_h264")
    monkeypatch.setenv("GST_CONVERTER", "videoconvert")
    cap, _ = open_video_capture(str(path), "gstreamer")
    n = 0
    while cap.grab():
        ok, frame = cap.retrieve()
        assert ok and frame.shape == (240, 320, 3)
        n += 1
    assert n == 10 and not cap.isOpened()

def test_deepstream_decoder_selection_uses_portable_factory_api():
    gi = pytest.importorskip("gi")
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    from stream_io import DeepStreamCapture

    Gst.init(None)
    sw = Gst.ElementFactory.find("avdec_h264")
    if sw is None:
        pytest.skip("avdec_h264 not installed")
    assert DeepStreamCapture._select_decoder(None, None, None, sw) == 2  # software decoder skipped
    assert DeepStreamCapture._select_decoder(None, None, None, Gst.ElementFactory.find("h264parse")) == 0


def test_helper_does_not_inherit_app_library_paths(monkeypatch):
    from stream_io.gstreamer.capture import _helper_env

    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/conda/lib")
    monkeypatch.setenv("PYTHONPATH", "/app")
    monkeypatch.delenv("GST_LD_LIBRARY_PATH", raising=False)
    env = _helper_env()
    assert "LD_LIBRARY_PATH" not in env and "PYTHONPATH" not in env and "PATH" in env
    monkeypatch.setenv("GST_LD_LIBRARY_PATH", "/opt/vendor/lib")
    assert _helper_env()["LD_LIBRARY_PATH"] == "/opt/vendor/lib"
