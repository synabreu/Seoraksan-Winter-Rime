#!/usr/bin/env python3
"""Lossless assembly of the released, already-rendered winter film.

The media live in 24 independently playable MP4s and one stereo M4A.
The small recipe records where the original MP4 interleaved their packets.
Only MP4 headers, chapter text, and any gaps are stored separately.
No FFmpeg installation is needed to restore a packaged project.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNT = 24
FRAMES = 450
TICK = 256                     # 1/60 s in a 15360 Hz video time base
AUDIO = COUNT
CONTAINER = AUDIO + 1
SHOTS = [Path(f"assets/shots/{n:02d}.mp4") for n in range(COUNT)]
PARTS = SHOTS + [Path("assets/mix.m4a")]
ARCHIVE = Path("project/archive")
RECIPE = ARCHIVE / "packets.json.gz"
HEADERS = ARCHIVE / "container.bin.gz"
MANIFEST = ARCHIVE / "manifest.json"
FILES = PARTS + [HEADERS, RECIPE, MANIFEST]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def probe(path):
    """Get offsets in decode order, keeping packet timestamps as exact integers."""
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=codec_name,start_pts,time_base,duration_ts,nb_frames,width,height,channels:"
        "packet=stream_index,pts,dts,duration,pos,size,flags", str(path)
    ])
    info = json.loads(data)
    return info["streams"], info["packets"]


def validate_video(stream, packets, shots):
    count = FRAMES * shots
    check(stream["codec_name"] == "h264" and stream["time_base"] == "1/15360"
          and (stream["width"], stream["height"]) == (1920, 1080)
          and stream["start_pts"] == 0 and stream["duration_ts"] == TICK * count
          and len(packets) == count == int(stream["nb_frames"]), "Video profile or duration mismatch")
    check(sorted(p["pts"] for p in packets) == list(range(0, count * TICK, TICK)),
          "Expected one PTS for each frame at exactly 60 fps")
    for n in range(0, count, FRAMES):
        check("K" in packets[n]["flags"] and packets[n]["pts"] == n * TICK,
              f"Frame {n} must be a closed shot boundary with a keyframe")


def validate_audio(stream):
    check(stream["codec_name"] == "aac" and stream["time_base"] == "1/48000"
          and stream["start_pts"] == 0 and stream["duration_ts"] == 180 * 48000
          and stream["channels"] == 2, "Expected 180 seconds of stereo AAC at 48 kHz")


def split(source, stage, n):
    part = stage / PARTS[n]
    # Seek separately to prevent the first shot acquiring the B-frame DTS offset.
    is_audio = n == AUDIO
    position = [] if is_audio else ["-ss", f"{n * 7.5:.1f}"]
    mapping = ["-map", "0:a:0"] if is_audio else ["-map", "0:v:0", "-frames:v", str(FRAMES)]
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", *position, "-i", str(source), *mapping,
        "-map_chapters", "-1", "-map_metadata", "-1", "-c", "copy",
        "-movflags", "+faststart", str(part)
    ], check=True)
    streams, packets = probe(part)
    check(len(streams) == 1, f"Unexpected track count in {part.name}")
    if is_audio:
        validate_audio(streams[0])
    else:
        validate_video(streams[0], packets, 1)
    return packets


def write_map(stage, source, tracks, split_packets):
    # Index each original payload by offset in the source MP4.  Payloads copy
    # directly from their playable part. The packets listed by ffprobe exclude
    # the MP4 atoms and chapter samples, so retain those bytes as literal data.
    ordered = []
    for n, destination in enumerate(split_packets):
        original = tracks[1] if n == AUDIO else tracks[0][n * FRAMES:(n + 1) * FRAMES]
        shift = 0 if n == AUDIO else n * FRAMES * TICK
        for old, new in zip(original, destination, strict=True):
            check(old["pts"] - shift == new["pts"] and old["dts"] - shift == new["dts"]
                  and old["size"] == new["size"], f"Packet timing or size changed in {PARTS[n]}")
            ordered.append((int(old["pos"]), n, int(new["pos"]), int(old["size"])))
    headers = bytearray()
    recipe = []
    with source.open("rb") as original:
        def copy_gap(end):
            size = end - original.tell()
            check(size >= 0, "Overlapping ranges")
            if size:
                recipe.append([CONTAINER, len(headers), size])
                headers.extend(original.read(size))
        for pos, n, offset, size in sorted(ordered):
            copy_gap(pos)
            recipe.append([n, offset, size])
            original.seek(size, os.SEEK_CUR)
        copy_gap(source.stat().st_size)
    check(len(headers) < 2_000_000, "Unexpectedly large non-media data")
    (stage / HEADERS).write_bytes(gzip.compress(bytes(headers), mtime=0))
    payload = json.dumps(recipe, separators=(",", ":")).encode("ascii")
    (stage / RECIPE).write_bytes(gzip.compress(payload, mtime=0))
    index = {
        "schema": 1,
        "master": fingerprint(source),
        "recipe_rows": "[part, offset, bytes] in master file order; 0-23 video, 24 mix, 25 inflated container",
        "packet_counts": {"video": len(tracks[0]), "audio": len(tracks[1])},
        "container_bytes": len(headers),
        "sources": {part.as_posix(): fingerprint(stage / part) for part in FILES[:-1]}
    }
    (stage / MANIFEST).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def assemble(base, destination):
    index = json.loads((base / MANIFEST).read_text(encoding="utf-8"))
    check(index["schema"] == 1, "Unsupported recipe")
    for part in FILES[:-1]:
        check(fingerprint(base / part) == index["sources"][part.as_posix()],
              f"{part} has changed. Use the unmodified project for exact restoration.")
    headers = gzip.decompress((base / HEADERS).read_bytes())
    recipe = json.loads(gzip.decompress((base / RECIPE).read_bytes()))
    with ExitStack() as stack:
        parts = [stack.enter_context((base / path).open("rb")) for path in PARTS]
        with destination.open("wb") as output:
            for n, offset, size in recipe:
                check(0 <= n <= CONTAINER and offset >= 0 and size > 0, "Invalid range")
                if n == CONTAINER:
                    data = headers[offset:offset + size]
                else:
                    parts[n].seek(offset)
                    data = parts[n].read(size)
                check(len(data) == size, "Truncated data")
                output.write(data)
    check(fingerprint(destination) == index["master"], "Reconstruction failed the SHA-256 check")
    return index["master"]["sha256"]


def pack(source, force):
    source = source.resolve(strict=True)
    for name in FILES:
        path = ROOT / name
        check(source != path.resolve(), "The input must be outside the archive assets")
        check(force or not path.exists(), f"{name} exists. Use --force only to replace the archive.")
    streams, packets = probe(source)
    tracks = [[p for p in packets if p["stream_index"] == i] for i in (0, 1)]
    validate_video(streams[0], tracks[0], COUNT)
    validate_audio(streams[1])
    with tempfile.TemporaryDirectory(dir=ROOT) as dirname:
        stage = Path(dirname)
        (stage / ARCHIVE).mkdir(parents=True)
        (stage / SHOTS[0].parent).mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            split_packets = list(pool.map(lambda n: split(source, stage, n), range(len(PARTS))))
        write_map(stage, source, tracks, split_packets)
        digest = assemble(stage, stage / "test.mp4")
        # Publish only once the trial assembly has matched the complete master.
        for path in FILES:
            (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
            (stage / path).replace(ROOT / path)
    print(f"24 shots × 450 frames and 180 s audio verified. SHA-256 {digest}")


def restore(output, force):
    output = output.resolve()
    check(output not in {(ROOT / name).resolve() for name in FILES}, "Cannot overwrite a source asset")
    check(force or not output.exists(), f"{output} exists. Use --force to replace it.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as dirname:
        trial = Path(dirname) / "restored.mp4"
        digest = assemble(ROOT, trial)
        trial.replace(output)
    print(f"Verified SHA-256 {digest}\n{output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    save = commands.add_parser("pack", help="split a compatible rendered master with FFmpeg")
    save.add_argument("source", type=Path)
    save.add_argument("--force", action="store_true", help="replace the archive assets")
    load = commands.add_parser("restore", help="recreate and verify the released MP4 using Python alone")
    load.add_argument("--output", type=Path, default=ROOT / "build/original.mp4")
    load.add_argument("--force", action="store_true", help="replace an existing output file")
    args = parser.parse_args()
    if args.operation == "pack":
        pack(args.source, args.force)
    else:
        restore(args.output, args.force)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
        sys.exit(f"archive: {exc}")
