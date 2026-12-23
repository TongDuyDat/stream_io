"""GStreamer decode child: hardware decode -> BGR frames on a private pipe.

Run with the system Python that has ``gi`` (``GST_PYTHON``), never imported by the app.
stdin: one line = source URL (kept out of argv so ``ps`` cannot show credentials).
Output (fd given by argv[1]): per frame ``<IIIfdd>`` width, height, row stride, fps, stream pts in ms (-1 = unknown),
camera time in Unix ms (0 = unknown, see ``stream_io/timeline.py``), then stride*height bytes.
C-library logging on fd 1/2 is discarded so it cannot corrupt the stream.
"""
import os
import struct
import sys
import threading
from urllib.parse import unquote, urlsplit, urlunsplit

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # stdlib-only stream_io/timeline.py
from timeline import RtcpClock  # noqa: E402

def pick(env, *candidates):
    """The env override if set, else the first installed element (hardware before CPU)."""
    if os.environ.get(env):
        return os.environ[env]
    return next((c for c in candidates if Gst.ElementFactory.find(c)), candidates[-1])

LATENCY = int(os.environ.get("GST_RTSP_LATENCY_MS", "200"))
MAX_BACKLOG_NS = int(float(os.environ.get("GST_MAX_BACKLOG_SECS", "1.0")) * Gst.SECOND)
DRIFT = 0.001  # the baseline may creep up this fast so a slow clock skew is not mistaken for backlog
CHAINS = {  # codec -> parser; the decoder wants byte-stream, access-unit aligned input
    "H264": ("rtph264depay", "h264parse", "video/x-h264"),
    "H265": ("rtph265depay", "h265parse", "video/x-h265"),
}


def main():
    out = os.fdopen(os.dup(int(sys.argv[1])), "wb", buffering=0)
    url = sys.stdin.readline().strip()
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    Gst.init(None)
    convert = pick("GST_CONVERTER", "qtivtransform", "videoconvert")
    loop = GLib.MainLoop()
    pipeline = Gst.Pipeline.new("capture")
    rtsp = url.lower().startswith(("rtsp://", "rtsps://"))
    if rtsp:
        src = Gst.ElementFactory.make("rtspsrc", None)
        # rtspsrc 1.16 does not percent-decode credentials embedded in the URL, so pass them as properties.
        parts = urlsplit(url)
        if parts.username is not None:
            src.set_property("user-id", unquote(parts.username))
            src.set_property("user-pw", unquote(parts.password or ""))
            host = parts.hostname + (f":{parts.port}" if parts.port else "")
            url = urlunsplit((parts.scheme, host, parts.path, parts.query, ""))
        src.set_property("location", url)
        src.set_property("protocols", "tcp")
        src.set_property("latency", LATENCY)
        src.set_property("timeout", 10_000_000)
        clock = RtcpClock(Gst, src)
        pipeline.add(src)
    else:
        src = Gst.ElementFactory.make("filesrc", None)
        src.set_property("location", url)
        parse = Gst.ElementFactory.make("parsebin", None)
        pipeline.add(src)
        pipeline.add(parse)
        src.link(parse)
        src = parse
        clock = None

    state = {"fps": 0.0}
    header = struct.Struct("<IIIfdd")
    # Live sources must never be paced by the consumer: a blocked write stalls the whole pipeline, RTSP data then
    # queues in TCP/jitterbuffer (seconds of delay) or is dropped late (corrupt frames). Keep only the newest
    # frame for a writer thread; files keep the blocking write so every frame is delivered.
    slot = {"frame": None, "done": False}
    ready = threading.Condition()

    def write_frames():
        while True:
            with ready:
                while slot["frame"] is None and not slot["done"]:
                    ready.wait()
                frame, slot["frame"] = slot["frame"], None
            if frame is None:
                return
            try:
                out.write(frame)
            except (BrokenPipeError, OSError):
                GLib.idle_add(loop.quit)
                return

    def on_sample(sink):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.EOS
        info = sample.get_caps().get_structure(0)
        width, height = info.get_int("width")[1], info.get_int("height")[1]
        ok, num, den = info.get_fraction("framerate")
        if ok and den:
            state["fps"] = num / den
        buf = sample.get_buffer()
        okm, mapped = buf.map(Gst.MapFlags.READ)
        if not okm:
            return Gst.FlowReturn.ERROR
        try:
            stride = mapped.size // height
            frame = bytearray(header.size + stride * height)
            pts = buf.pts
            known = pts != Gst.CLOCK_TIME_NONE
            header.pack_into(frame, 0, width, height, stride, state["fps"], pts / Gst.MSECOND if known else -1.0,
                             clock.camera_ms(pts) if clock is not None and known else 0.0)
            frame[header.size:] = mapped.data[: stride * height]
        finally:
            buf.unmap(mapped)
        if rtsp:
            with ready:
                slot["frame"] = frame  # replaces a frame the consumer has not taken yet
                ready.notify()
            return Gst.FlowReturn.OK
        try:
            out.write(frame)
        except (BrokenPipeError, OSError):
            loop.quit()
            return Gst.FlowReturn.ERROR
        return Gst.FlowReturn.OK

    live = {"base": None, "at": 0, "need_key": False}

    def drop_stale(_pad, info):
        """A decoder slower than the stream blocks the socket read, so seconds queue up in TCP. Skip to a fresh keyframe."""
        buf = info.get_buffer()
        if buf.pts == Gst.CLOCK_TIME_NONE:
            return Gst.PadProbeReturn.OK
        now = pipeline.get_clock().get_time() - pipeline.get_base_time()
        age = now - buf.pts
        base = age if live["base"] is None else min(age, live["base"] + DRIFT * (now - live["at"]))
        live["base"], live["at"] = base, now
        stale = age - base > MAX_BACKLOG_NS
        live["need_key"] = live["need_key"] or stale
        if live["need_key"] and (stale or buf.has_flags(Gst.BufferFlags.DELTA_UNIT)):
            return Gst.PadProbeReturn.DROP
        live["need_key"] = False
        return Gst.PadProbeReturn.OK

    def attach(pad, _data=None):
        caps = pad.get_current_caps() or pad.query_caps(None)
        info = caps.get_structure(0)
        if info.get_string("media") not in (None, "video") or (not rtsp and not info.get_name().startswith("video/x-h26")):
            return
        if rtsp:
            depay, parser, media = CHAINS.get((info.get_string("encoding-name") or "").upper(), (None,) * 3)
        else:
            depay, parser, media = None, None, info.get_name()
        if rtsp and depay is None:
            return
        if not rtsp:
            parser = "h265parse" if media.endswith("265") else "h264parse"
        head = f"{depay} ! {parser} !" if rtsp else f"{parser} !"
        h265 = media.endswith("265")
        decode = os.environ.get("GST_DECODER_H265") if h265 else None
        decode = decode or pick("GST_DECODER", "qtic2vdec", "avdec_h265" if h265 else "avdec_h264")
        desc = (f"{head} {media},stream-format=byte-stream,alignment=au ! {decode} name=dec ! {convert} ! "
                "video/x-raw,format=BGR ! appsink name=sink emit-signals=true max-buffers=2 drop=true sync=false")
        sinkbin = Gst.parse_bin_from_description(desc, True)
        pipeline.add(sinkbin)
        sinkbin.sync_state_with_parent()
        pad.link(sinkbin.get_static_pad("sink"))
        sinkbin.get_by_name("sink").connect("new-sample", on_sample)
        if rtsp:
            sinkbin.get_by_name("dec").get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, drop_stale)

    src.connect("pad-added", lambda _e, pad: attach(pad))
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message::error", lambda *_: loop.quit())
    bus.connect("message::eos", lambda *_: loop.quit())
    if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        return 2
    writer = threading.Thread(target=write_frames, daemon=True)
    writer.start()
    try:
        loop.run()
    finally:
        pipeline.set_state(Gst.State.NULL)
        with ready:
            slot["done"] = True
            ready.notify()
        writer.join(timeout=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
