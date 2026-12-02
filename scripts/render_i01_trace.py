"""Encode an MP4 visualization of Franka link origins captured during replay."""

import argparse
import csv
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = (960, 520)


def read_trace(path):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        body_names = [
            key.removesuffix("_x_w_m")
            for key in rows.fieldnames or []
            if key.startswith("panda_") and key.endswith("_x_w_m")
        ]
        frames = []
        for row in rows:
            positions = [
                tuple(float(row[f"{name}_{axis}_w_m"]) for axis in "xyz")
                for name in [*body_names, "target"]
            ]
            frames.append((float(row["sim_time_s"]), float(row["position_error_m"]), positions))
    if len(frames) < 2 or body_names[-1:] != ["panda_hand"]:
        raise ValueError("Expected multiple rollout frames ending with panda_hand.")
    return frames


def render(trace, video):
    frames = read_trace(trace)
    fps = 1.0 / (frames[1][0] - frames[0][0])
    coords = list(zip(*(point for _, _, points in frames for point in points)))
    center = [(min(axis) + max(axis)) / 2 for axis in coords]
    scale = 330 / max(1.0, *(max(axis) - min(axis) for axis in coords))

    encoder = shutil.which("ffmpeg")
    if encoder is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        encoder = get_ffmpeg_exe()
    temp_video = video.with_name(video.stem + ".partial.mp4")
    command = [
        encoder, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s:v", f"{SIZE[0]}x{SIZE[1]}", "-r", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp_video),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for time_s, error_m, points in frames:
            frame = Image.new("RGB", SIZE, "#101827")
            draw = ImageDraw.Draw(frame)
            draw.text((30, 20), "Franka Reach | Isaac Lab physics replay", fill="#f3f6fb")
            draw.text((30, 42), f"Time {time_s:.2f} s    Panda hand error {1000 * error_m:.1f} mm", fill="#a9bdd7")
            for left, vertical, label in [(30, 2, "X / Z (m)"), (495, 1, "X / Y (m)")]:
                draw.rectangle((left, 73, left + 435, 470), fill="#1a2638", outline="#354764")
                draw.text((left + 14, 87), label, fill="#f3f6fb")
                projected = [
                    (left + 217 + (p[0] - center[0]) * scale, 280 - (p[vertical] - center[vertical]) * scale)
                    for p in points
                ]
                *body, target = projected
                draw.line(body, fill="#66bbfc", width=5)
                for x, y in body:
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#e4f2ff")
                x, y = target
                draw.line((x - 8, y, x + 8, y), fill="#f8c769", width=3)
                draw.line((x, y - 8, x, y + 8), fill="#f8c769", width=3)
            draw.text((30, 485), "Blue: measured link origins", fill="#66bbfc")
            draw.text((245, 485), "Gold: target position", fill="#f8c769")
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg failed to encode the replay video.")
    temp_video.replace(video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    render(args.trace, args.video)
