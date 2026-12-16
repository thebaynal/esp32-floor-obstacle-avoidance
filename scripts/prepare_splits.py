#!/usr/bin/env python3
"""Create session-separated train/val/test CSV splits (prevents frame leakage).

By default, sessions containing 'val' go to val.csv, sessions containing 'test' go to
test.csv, and all other sessions go to train.csv. You can also pass explicit lists via
--val-sessions and --test-sessions.

Example:
    python scripts/prepare_splits.py
    python scripts/prepare_splits.py --val-sessions val_room --test-sessions test_unseen
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_session_pairs(
    frames_dir: Path, masks_dir: Path
) -> dict[str, list[tuple[Path, Path]]]:
    """Return {session_name: [(image_path, mask_path), ...]} verifying every frame has a mask."""
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")

    sessions: dict[str, list[tuple[Path, Path]]] = {}
    missing_masks: list[Path] = []

    for session_dir in sorted(p for p in frames_dir.iterdir() if p.is_dir()):
        session = session_dir.name
        pairs: list[tuple[Path, Path]] = []
        for img_path in sorted(
            p for p in session_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ):
            mask_path = (masks_dir / session / img_path.name).with_suffix(".png")
            if not mask_path.exists():
                missing_masks.append(mask_path)
            else:
                pairs.append((img_path, mask_path))
        if pairs:
            sessions[session] = pairs

    if missing_masks:
        preview = "\n  ".join(str(p) for p in missing_masks[:5])
        raise FileNotFoundError(
            f"Missing {len(missing_masks)} masks (run scripts/auto_label.py first). Examples:\n  {preview}"
        )
    if not sessions:
        raise ValueError(f"No valid session folders with frames+masks found in {frames_dir}")
    return sessions


def assign_sessions_to_splits(
    session_names: list[str],
    val_sessions: list[str] | None = None,
    test_sessions: list[str] | None = None,
) -> dict[str, list[str]]:
    """Assign entire sessions to train/val/test with zero overlap."""
    all_set = set(session_names)
    val_set = set(val_sessions or [])
    test_set = set(test_sessions or [])

    if not val_set and not test_set:
        for name in session_names:
            low = name.lower()
            if "test" in low:
                test_set.add(name)
            elif "val" in low:
                val_set.add(name)

    unknown = (val_set | test_set) - all_set
    if unknown:
        raise ValueError(f"Requested sessions not found on disk: {sorted(unknown)}")
    overlap = val_set & test_set
    if overlap:
        raise ValueError(f"Sessions cannot be in both val and test: {sorted(overlap)}")

    train_list = sorted(all_set - val_set - test_set)
    val_list = sorted(val_set)
    test_list = sorted(test_set)

    if not train_list:
        raise ValueError("Train split would be empty! Add training sessions or adjust --val-sessions/--test-sessions.")
    if not val_list:
        raise ValueError(
            "Validation split is empty! Name a session with 'val' (e.g. val_room) or pass --val-sessions."
        )

    return {"train": train_list, "val": val_list, "test": test_list}


def write_split_csv(
    csv_path: Path,
    sessions: dict[str, list[tuple[Path, Path]]],
    session_names: list[str],
) -> int:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "mask_path", "session"])
        for session in session_names:
            for img_path, mask_path in sessions[session]:
                writer.writerow([img_path.as_posix(), mask_path.as_posix(), session])
                count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate leak-free session-based train/val/test splits.")
    parser.add_argument("--frames-dir", default=Path("data/frames"), type=Path)
    parser.add_argument("--masks-dir", default=Path("data/masks"), type=Path)
    parser.add_argument("--splits-dir", default=Path("data/splits"), type=Path)
    parser.add_argument("--val-sessions", nargs="*", default=None, help="Explicit validation session names")
    parser.add_argument("--test-sessions", nargs="*", default=None, help="Explicit test session names")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sessions = collect_session_pairs(args.frames_dir, args.masks_dir)
    split_map = assign_sessions_to_splits(
        list(sessions.keys()),
        val_sessions=args.val_sessions,
        test_sessions=args.test_sessions,
    )

    print("Session-based split summary (zero room overlap):")
    for split_name in ("train", "val", "test"):
        names = split_map[split_name]
        if not names:
            print(f"  {split_name:5s}: 0 frames (no sessions assigned)")
            continue
        csv_path = args.splits_dir / f"{split_name}.csv"
        n = write_split_csv(csv_path, sessions, names)
        print(f"  {split_name:5s}: {n:4d} frames from {names} -> {csv_path}")


if __name__ == "__main__":
    main()
