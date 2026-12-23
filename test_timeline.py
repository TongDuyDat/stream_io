"""Camera time (CAP_PROP_NTP_MSEC) matches FFmpeg's AV_PKT_DATA_PRFT for the same frame on every backend.

The live check needs an RTSP stream whose luma encodes the frame index (16 + 8 * (n % 25)) and whose server
sends RTCP sender reports, e.g. MediaMTX fed by ffmpeg; set STREAM_IO_TEST_RTSP to its URL.
"""
import os
import struct
import threading
import time

import pytest

from stream_io import CAP_PROP_NTP_MSEC, open_video_capture
from stream_io.timeline import PtsClock, frame_wallclock_us, ntp_to_us, sender_reports

RTSP = os.getenv("STREAM_IO_TEST_RTSP")

def test_wallclock_follows_ffmpeg_rounding_and_rtp_wraparound():
    ntp = ((2_208_988_800 + 1_700_000_000) << 32) | 0x80000000  # .5 s past a Unix second
    base = 1_700_000_000_500_000
    assert ntp_to_us(ntp) - 2_208_988_800_000_000 == base
    assert frame_wallclock_us(ntp, 1000, 1000 + 3600, 90000) == base + 40_000
    assert frame_wallclock_us(ntp, 1000, 1000 - 3600, 90000) == base - 40_000  # frame before the report
    assert frame_wallclock_us(ntp, 0xFFFFFF00, 0x00000100, 90000) == base + 5_689  # 512 ticks across the wrap
    assert frame_wallclock_us(ntp, 0, 1, 90000) == base + 11  # 11.11 us rounds to nearest
    assert frame_wallclock_us(ntp, 0, 0xFFFFFFFF, 90000) == base - 11

def test_sender_reports_skip_other_rtcp_packets():
    rr = bytes([0x80, 201, 0, 1]) + struct.pack("!I", 7)
    sr = bytes([0x80, 200, 0, 6]) + struct.pack("!IQI", 42, 123 << 32, 9000) + bytes(8)
    assert list(sender_reports(rr + sr)) == [(42, 123 << 32, 9000)]
    assert list(sender_reports(rr)) == []

def test_pts_clock_exact_then_offset():
    clock = PtsClock(1 / 90)
    assert clock.camera_ms(3600) == 0.0  # no sender report yet
    clock.add(3600, 1000.0)
    clock.add(7200, 1040.5)
    assert clock.camera_ms(3600) == 1000.0
    assert clock.camera_ms(10800) == pytest.approx(1080.5)

def _index(frame) -> int:
    h, w = frame.shape[:2]
    gray = float(frame[h // 4:3 * h // 4, w // 4:3 * w // 4].mean())
    return round((gray * 219 / 255) / 8) % 25

def _reference(stop, out):
    """What an FFmpeg client sees: decoded frame pts -> PRFT of its packet."""
    import av

    with av.open(RTSP, options={"rtsp_transport": "tcp"}) as container:
        stream = container.streams.video[0]
        prft = {}
        for packet in container.demux(stream):
            if stop.is_set():
                return
            if packet.pts is not None and packet.has_sidedata("prft"):
                prft[packet.pts] = struct.unpack_from("<q", bytes(packet.get_sidedata("prft")))[0] / 1000
            for frame in packet.decode():
                if frame.pts in prft:
                    out.append((_index(frame.to_ndarray(format="bgr24")), prft[frame.pts]))

@pytest.mark.skipif(not RTSP, reason="set STREAM_IO_TEST_RTSP to an indexed RTSP stream with RTCP")
@pytest.mark.parametrize("backend", ["ffmpeg", "gstreamer"])
def test_camera_time_matches_ffmpeg_prft(backend, monkeypatch):
    monkeypatch.setenv("GST_DECODER", "avdec_h264")
    monkeypatch.setenv("GST_CONVERTER", "videoconvert")
    stop, reference = threading.Event(), []
    worker = threading.Thread(target=_reference, args=(stop, reference), daemon=True)
    worker.start()
    cap, _ = open_video_capture(RTSP, backend)
    assert cap is not None
    seen = []
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            assert ok
            if cap.get(CAP_PROP_NTP_MSEC) > 0:
                seen.append((_index(frame), cap.get(CAP_PROP_NTP_MSEC)))
    finally:
        cap.release()
        stop.set()
        worker.join(5)
    by_index = {}
    for index, ntp in reference:
        by_index.setdefault(index, []).append(ntp)
    first, last = min(ntp for _, ntp in reference), max(ntp for _, ntp in reference)
    # The index repeats every second; pair each frame with the reference frame of the same index nearest in time.
    errors = [min(abs(ntp - ref) for ref in by_index[index]) for index, ntp in seen
              if index in by_index and first <= ntp <= last]
    assert len(errors) > 100, (len(seen), len(reference))
    assert max(errors) <= 0.001, sorted(errors)[-5:]
