#!/usr/bin/env python3
"""
clip_video.py - cut a time range out of a video and save it as a new file.

    python clip_video.py input.mp4 00:01:30 00:02:45
    python clip_video.py input.mp4 90 165 -o clip.mp4
    python clip_video.py input.mp4 1:30 2:45 --copy
    python clip_video.py input.mp4 1:30 2:45 --audio-only
    python clip_video.py input.mp4 1:30 2:45 --audio-only -o clip.mp3

Times can be seconds (90, 90.5), MM:SS or HH:MM:SS(.ms).

Default mode re-encodes, so the cut is exact to the frame.
--copy skips re-encoding: instant and lossless, but the cut snaps to the
nearest keyframe, so the clip can start up to a few seconds early.

--audio-only (-a) drops the picture and saves just the sound. By default
that is a lossless .wav at the source sample rate; give -o with .flac, .mp3,
.m4a, .opus or .ogg for another format. With --copy the original audio
stream is saved untouched.

Needs ffmpeg: either installed and on PATH, or `pip install imageio-ffmpeg`.
The original file is never modified.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Install ffmpeg, or run: pip install imageio-ffmpeg")


def parse_time(text):
    """'90', '90.5', '1:30', '00:01:30.250' -> seconds as float."""
    try:
        parts = [float(p) for p in text.strip().split(":")]
    except ValueError:
        raise argparse.ArgumentTypeError("invalid time: %r" % text)
    if not 1 <= len(parts) <= 3 or any(p < 0 for p in parts):
        raise argparse.ArgumentTypeError("invalid time: %r" % text)
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


def label(seconds):
    """Seconds -> filename-safe label such as 00h01m30s or 00h01m30.5s."""
    whole = int(seconds)
    frac = ("%.3f" % (seconds - whole))[1:].rstrip("0").rstrip(".")
    return "%02dh%02dm%02d%ss" % (whole // 3600, whole % 3600 // 60, whole % 60, frac)


# --audio-only: output extension -> ffmpeg audio encoder options
AUDIO_ENCODERS = {
    ".wav": ["-c:a", "pcm_s16le"],
    ".flac": ["-c:a", "flac"],
    ".mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
    ".m4a": ["-c:a", "aac", "-b:a", "192k"],
    ".aac": ["-c:a", "aac", "-b:a", "192k"],
    ".opus": ["-c:a", "libopus", "-b:a", "128k"],
    ".ogg": ["-c:a", "libvorbis", "-q:a", "5"],
}
# --audio-only --copy: source audio codec -> a container that can hold it
COPY_EXTENSIONS = {"aac": ".m4a", "mp3": ".mp3", "opus": ".opus",
                   "vorbis": ".ogg", "flac": ".flac"}


def probe(ffmpeg, path):
    """Return (length in seconds or None, audio codec name or None)."""
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                         capture_output=True, text=True, errors="replace").stderr
    duration = None
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if m:
        duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = re.search(r"Stream #\S+ Audio: (\w+)", out)
    return duration, (m.group(1) if m else None)


def main():
    ap = argparse.ArgumentParser(description="Cut a time range out of a video into a new file.")
    ap.add_argument("input", help="source video")
    ap.add_argument("start", type=parse_time, help="start time (seconds, MM:SS or HH:MM:SS)")
    ap.add_argument("end", type=parse_time, help="end time (seconds, MM:SS or HH:MM:SS)")
    ap.add_argument("-o", "--output", help="output file (default: <input>_<start>-<end>.<ext>)")
    ap.add_argument("--copy", action="store_true",
                    help="no re-encoding: fast and lossless, but cuts at keyframes")
    ap.add_argument("-a", "--audio-only", action="store_true",
                    help="save only the sound (default .wav; -o picks another format)")
    ap.add_argument("--overwrite", action="store_true", help="replace the output file if it exists")
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        sys.exit("Input file not found: %s" % args.input)
    if args.end <= args.start:
        sys.exit("End time must be after start time.")

    ffmpeg = find_ffmpeg()
    total, audio_codec = probe(ffmpeg, args.input)
    if args.audio_only and audio_codec is None:
        sys.exit("No audio track found in: %s" % args.input)
    if total is not None:
        if args.start >= total:
            sys.exit("Start time is past the end of the video (length %.1f s)." % total)
        if args.end > total:
            print("Note: end time is past the end of the video; clipping to %.1f s." % total)
            args.end = total

    stem, ext = os.path.splitext(args.input)
    if args.audio_only:
        if args.copy:
            ext = ".wav" if audio_codec.startswith("pcm_") else COPY_EXTENSIONS.get(audio_codec, ".mka")
        else:
            ext = ".wav"
            if args.output:
                out_ext = os.path.splitext(args.output)[1].lower()
                if out_ext not in AUDIO_ENCODERS:
                    sys.exit("Unsupported audio format %r. Use one of: %s"
                             % (out_ext, " ".join(sorted(AUDIO_ENCODERS))))
    output = args.output or "%s_%s-%s%s" % (stem, label(args.start), label(args.end), ext)
    if os.path.abspath(output) == os.path.abspath(args.input):
        sys.exit("Output must be a different file from the input.")
    if os.path.exists(output) and not args.overwrite:
        sys.exit("Output already exists: %s (use --overwrite to replace it)" % output)

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
           "-ss", "%.3f" % args.start, "-i", args.input,
           "-t", "%.3f" % (args.end - args.start)]
    if args.audio_only:
        cmd += ["-vn", "-sn", "-dn", "-map", "0:a:0"]
        if args.copy:
            cmd += ["-c:a", "copy"]
        else:
            cmd += AUDIO_ENCODERS[os.path.splitext(output)[1].lower()]
    elif args.copy:
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    else:
        cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "medium",
                "-c:a", "aac", "-b:a", "192k"]
    cmd.append(output)

    result = subprocess.run(cmd)
    if result.returncode != 0 or not os.path.exists(output) or os.path.getsize(output) == 0:
        if os.path.exists(output) and os.path.getsize(output) == 0:
            os.remove(output)
        sys.exit("ffmpeg failed; no clip was written.")
    print("Saved %s (%.1f s, %.1f MB)" % (
        output, args.end - args.start, os.path.getsize(output) / 2**20))


if __name__ == "__main__":
    main()
