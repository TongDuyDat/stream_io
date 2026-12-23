"""Camera wall clock of each frame, computed exactly like FFmpeg's RTSP demuxer computes AV_PKT_DATA_PRFT.

A client that reads the same camera with FFmpeg (packet side data ``AV_PKT_DATA_PRFT``) gets the same
number for the same frame, so metadata keyed by it lines up with any other RTSP session to that camera.
Stdlib only: the GStreamer helper imports this file under the system Python.
"""
import struct

# Last grabbed frame's camera time in Unix ms (`cap.get(CAP_PROP_NTP_MSEC)`); 0 until the camera's first
# RTCP sender report, and for files and webcams. Outside OpenCV's property ids.
CAP_PROP_NTP_MSEC = 0x4E5450
NTP_OFFSET_US = 2_208_988_800 * 1_000_000  # 1900 -> 1970
_MAX_KEYS = 512

def ntp_to_us(ntp: int) -> int:
    """FFmpeg ff_parse_ntp_time()."""
    return (ntp >> 32) * 1_000_000 + (ntp & 0xFFFFFFFF) * 1_000_000 // 0xFFFFFFFF

def frame_wallclock_us(sr_ntp: int, sr_rtp: int, rtp: int, clock_rate: int) -> int:
    """FFmpeg rtp_set_prft(): sender-report NTP plus the int32 RTP delta, rescaled with round-half-away."""
    delta = ((rtp - sr_rtp + 0x80000000) & 0xFFFFFFFF) - 0x80000000
    q, r = divmod(abs(delta) * 1_000_000, clock_rate)
    q += 2 * r >= clock_rate
    return ntp_to_us(sr_ntp) - NTP_OFFSET_US + (q if delta >= 0 else -q)

def sender_reports(data: bytes):
    """(ssrc, ntp, rtp timestamp) of each sender report in a compound RTCP packet."""
    i = 0
    while i + 4 <= len(data):
        if data[i + 1] == 200 and i + 20 <= len(data):
            yield struct.unpack_from("!IQI", data, i + 4)
        i += (int.from_bytes(data[i + 2:i + 4], "big") + 1) * 4

def _remember(table: dict, key, value) -> None:
    table[key] = value
    if len(table) > _MAX_KEYS:
        del table[next(iter(table))]

class PtsClock:
    """Camera ms by stream pts: exact for every pts a packet announced; otherwise the newest pts->camera offset."""

    def __init__(self, ms_per_tick: float) -> None:
        self._scale = ms_per_tick
        self._by_pts: dict = {}
        self._offset = None

    def add(self, pts: int, camera_ms: float) -> None:
        _remember(self._by_pts, pts, camera_ms)
        self._offset = camera_ms - pts * self._scale

    def camera_ms(self, pts) -> float:
        if pts is None:
            return 0.0
        exact = self._by_pts.get(pts)
        if exact is not None:
            return exact
        return 0.0 if self._offset is None else pts * self._scale + self._offset

class RtcpClock(PtsClock):
    """Camera time for a GStreamer ``rtspsrc``, keyed by buffer pts (ns), which decoders carry to the frame.

    RTP and RTCP are read where they enter rtpbin, in arrival order, so each frame uses the sender report
    FFmpeg would have seen at that point; the pts is read where rtspsrc pushes the packet out (after the jitterbuffer).
    """

    def __init__(self, Gst, rtspsrc) -> None:
        super().__init__(1e-6)
        self._Gst = Gst
        self._sr: dict = {}        # ssrc -> (ntp, rtp) of the newest sender report
        self._arrived: dict = {}   # (ssrc, rtp) -> sender report in force when that packet arrived
        rtspsrc.connect("new-manager", self._on_manager)
        rtspsrc.connect("pad-added", self._on_output)

    def _probe(self, pad, handler, *args) -> None:
        def each(_pad, info):
            if info.type & self._Gst.PadProbeType.BUFFER_LIST:
                buffers = info.get_buffer_list()
                for i in range(buffers.length()):
                    handler(buffers.get(i), *args)
            else:
                handler(info.get_buffer(), *args)
            return self._Gst.PadProbeReturn.OK
        pad.add_probe(self._Gst.PadProbeType.BUFFER | self._Gst.PadProbeType.BUFFER_LIST, each)

    def _on_manager(self, _src, manager) -> None:
        manager.connect("pad-added", self._on_input)

    def _on_input(self, _bin, pad) -> None:
        name = pad.get_name()
        if name.startswith("recv_rtcp_sink_"):
            self._probe(pad, self._on_rtcp)
        elif name.startswith("recv_rtp_sink_"):
            self._probe(pad, self._on_rtp)

    def _on_rtcp(self, buf) -> None:
        for ssrc, ntp, rtp in sender_reports(buf.extract_dup(0, buf.get_size())):
            self._sr[ssrc] = (ntp, rtp)

    def _on_rtp(self, buf) -> None:
        if buf.get_size() >= 12:
            rtp, ssrc = struct.unpack("!II", buf.extract_dup(4, 8))
            sr = self._sr.get(ssrc)
            if sr is not None:
                _remember(self._arrived, (ssrc, rtp), sr)

    def _on_output(self, _src, pad) -> None:
        caps = pad.get_current_caps() or pad.query_caps(None)
        ok, rate = caps.get_structure(0).get_int("clock-rate")
        if ok and rate > 0:
            self._probe(pad, self._on_packet, rate)

    def _on_packet(self, buf, rate) -> None:
        if buf.pts == self._Gst.CLOCK_TIME_NONE or buf.get_size() < 12:
            return
        rtp, ssrc = struct.unpack("!II", buf.extract_dup(4, 8))
        sr = self._arrived.get((ssrc, rtp))
        if sr is not None:
            self.add(buf.pts, frame_wallclock_us(sr[0], sr[1], rtp, rate) / 1000)
