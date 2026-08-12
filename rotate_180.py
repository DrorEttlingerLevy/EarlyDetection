from pathlib import Path
import argparse
import re
import subprocess
import sys

ROOT = Path(r"D:\Fishbain et al\ex_2_sick_fish")
MIN_TS = "20250403140951"
PATTERN = re.compile(r"^D01_(\d{14})\.mp4$", re.IGNORECASE)


def find_matches(root: Path) -> list[Path]:
    matches = []
    for path in root.rglob("*.mp4"):
        m = PATTERN.match(path.name)
        if not m:
            continue
        if m.group(1) > MIN_TS:
            matches.append(path)
    return sorted(matches)


def rotate_180_gpu(src: Path, dst: Path, *, duration: float | None = None) -> None:
    """Rotate 180° with CUDA decode + transpose_cuda + NVENC encode. Audio copied."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-stats",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(src),
    ]
    if duration is not None:
        cmd.extend(["-t", str(duration)])
    cmd.extend(
        [
            # two 90° clockwise CUDA transposes = 180°
            "-vf",
            "transpose_cuda=1,transpose_cuda=1",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-cq",
            "19",
            # source audio is often pcm_alaw (not MP4-copyable)
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(dst),
        ]
    )
    subprocess.run(cmd, check=True)


def overwrite_rotated(src: Path) -> None:
    """Write to a temp file in the same folder, then replace the original."""
    tmp = src.with_name(f".{src.stem}.rotating{src.suffix}")
    try:
        rotate_180_gpu(src, tmp)
        tmp.replace(src)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Rotate D01 mp4s 180° with GPU")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Process only the first matching video",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Skip the first N matching videos (already done)",
    )
    parser.add_argument(
        "--preview-seconds",
        type=float,
        default=None,
        help="If set, write a short preview (does not overwrite originals)",
    )
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=Path(r"c:\Users\dror\Projects\EarlyDetection\rotate_180_preview.mp4"),
        help="Output path for --preview-seconds",
    )
    args = parser.parse_args()

    matches = find_matches(ROOT)
    if not matches:
        print("No matching videos found.")
        sys.exit(1)

    print(f"Found {len(matches)} matching videos")

    if args.preview_seconds is not None:
        src = matches[0]
        print(f"Preview ({args.preview_seconds}s) from:\n  {src}")
        print(f"Writing:\n  {args.preview_out}")
        rotate_180_gpu(src, args.preview_out, duration=args.preview_seconds)
        print("Done. Open the preview and check orientation.")
        return

    targets = matches[:1] if args.test else matches[args.skip :]
    if args.skip and not args.test:
        print(f"Skipping first {args.skip}; processing {len(targets)}")
    for i, src in enumerate(targets, 1):
        print(f"[{i}/{len(targets)}] Rotating in place:\n  {src}", flush=True)
        overwrite_rotated(src)
        print("  OK", flush=True)

    print(f"\nFinished {len(targets)} video(s).")


if __name__ == "__main__":
    main()
