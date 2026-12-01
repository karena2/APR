"""Web copy of the explainer video, and its poster image.

    python tools/make_video.py [--video PATH/TO/video.mp4] [--poster-time SECONDS]      (needs PyAV and Pillow)

Reads the rendered video (by default ../video/out/agent_phase_retrieval_share.mp4, next to the webpage folder) and
writes
    static/videos/agent_phase_retrieval.mp4   the same pictures, with the index of the file moved to its beginning
                                              ("fast start"), so that a browser can start playing while it downloads
    static/images/video_poster.jpg            the frame shown before the video is played
Run it again whenever the video is rendered again.
"""
import argparse
from pathlib import Path

import av

HERE = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--video", default=str(HERE.parent / "video" / "out" / "agent_phase_retrieval_share.mp4"))
parser.add_argument("--poster-time", type=float, default=186.0, help="time (s) of the frame used as poster")
args = parser.parse_args()
SRC = Path(args.video)
VIDEO = HERE / "static" / "videos" / "agent_phase_retrieval.mp4"
POSTER = HERE / "static" / "images" / "video_poster.jpg"
VIDEO.parent.mkdir(parents=True, exist_ok=True)

# 1. copy the stream without re-encoding, index first
with av.open(str(SRC)) as src, av.open(str(VIDEO), mode="w", options={"movflags": "faststart"}) as out:
    stream = src.streams.video[0]
    new = out.add_stream_from_template(template=stream)
    out.metadata["title"] = "Agent Phase Retrieval: Adaptive Optimization via Reinforcement Learning"
    for packet in src.demux(stream):
        if packet.dts is None:
            continue
        packet.stream = new
        out.mux(packet)
    duration = float(stream.duration * stream.time_base)
    size = (stream.width, stream.height)

# 2. poster: the frame at the requested time, at 1280 pixels wide
with av.open(str(VIDEO)) as c:
    stream = c.streams.video[0]
    c.seek(int(max(args.poster_time - 2.0, 0.0) / stream.time_base), stream=stream)
    frame = None
    for frame in c.decode(stream):
        if float(frame.pts * stream.time_base) >= args.poster_time:
            break
    image = frame.to_image().convert("RGB")
    image = image.resize((1280, round(1280 * image.height / image.width)))
    image.save(POSTER, quality=88, optimize=True, progressive=True)

# 3. check: the index ("moov") must come before the pictures ("mdat")
head = VIDEO.read_bytes()[:4096]
fast = 0 <= head.find(b"moov") < (head.find(b"mdat") if b"mdat" in head else len(head))
print("%s: %d x %d, %.1f s, %.1f MB, fast start: %s" % (VIDEO.relative_to(HERE), size[0], size[1], duration,
                                                         VIDEO.stat().st_size / 1e6, "yes" if fast else "NO"))
print("%s: %d x %d, %.0f kB (frame at %.0f s)" % (POSTER.relative_to(HERE), image.width, image.height,
                                                  POSTER.stat().st_size / 1e3, args.poster_time))
