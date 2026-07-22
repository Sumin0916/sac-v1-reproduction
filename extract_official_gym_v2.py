"""Aggregate the five Gaussian-policy seeds from the authors' benchmark ZIP."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


DRIVE_FILE_ID = "1I0NUrAzU7wwJQiX_MSmr1LvshjDZ4gSh"
README_URL = "https://github.com/haarnoja/sac#benchmark-results"
ENV_PREFIXES = {
    "Hopper-v5": "hopper",
    "Walker2d-v5": "walker",
    "HalfCheetah-v5": "half-cheetah",
    "Ant-v5": "ant",
    "Humanoid-v5": "humanoid",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("reference") / "official_gym_v2" / "20180823-gym-v2-results.zip",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reference") / "official_gym_v2" / "data",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_progress(archive: zipfile.ZipFile, member: str) -> Tuple[np.ndarray, np.ndarray]:
    text = io.TextIOWrapper(archive.open(member), encoding="utf-8")
    reader = csv.DictReader(text)
    rows = list(reader)
    steps = np.asarray([int(float(row["total-samples"])) for row in rows], dtype=np.int64)
    returns = np.asarray([float(row["return-average"]) for row in rows], dtype=np.float64)
    return steps, returns


def _aggregate(runs: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid = np.unique(np.concatenate([steps for steps, _ in runs]))
    values = np.stack(
        [np.interp(grid, steps, returns, left=np.nan, right=np.nan) for steps, returns in runs]
    )
    valid = np.all(np.isfinite(values), axis=0)
    values = values[:, valid]
    grid = grid[valid]
    return grid, np.mean(values, axis=0), np.min(values, axis=0), np.max(values, axis=0)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_readme": README_URL,
        "google_drive_file_id": DRIVE_FILE_ID,
        "archive": str(args.archive.as_posix()),
        "archive_sha256": _sha256(args.archive),
        "experiment_family": "20180823-merge-check-gaussian-1",
        "important_mismatch": (
            "This archive is Gym-v2 with target_entropy=auto and reward_scale=1.0; "
            "it is not the fixed-temperature Gym-v1 experiment plotted in arXiv:1801.01290v2 Figure 1."
        ),
        "environments": {},
    }

    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        for env_name, prefix in ENV_PREFIXES.items():
            pattern = re.compile(
                rf"^{re.escape(prefix)}/default/20180823-merge-check-gaussian-1/"
                rf"merge-check-gaussian-1-(\d+)/progress\.csv$"
            )
            members = sorted(
                ((int(match.group(1)), name) for name in names if (match := pattern.match(name))),
                key=lambda item: item[0],
            )
            if len(members) != 5:
                raise ValueError(f"Expected 5 Gaussian seeds for {prefix}, found {len(members)}")

            runs = [_load_progress(archive, member) for _, member in members]
            steps, mean, minimum, maximum = _aggregate(runs)
            output = args.output_dir / f"{env_name}.csv"
            with output.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("step", "mean_return", "min_return", "max_return"))
                writer.writerows(
                    (int(step), f"{avg:.6f}", f"{low:.6f}", f"{high:.6f}")
                    for step, avg, low, high in zip(steps, mean, minimum, maximum)
                )

            variant_member = members[0][1].replace("progress.csv", "variant.json")
            variant = json.loads(archive.read(variant_member))
            manifest["environments"][env_name] = {
                "seeds": [seed for seed, _ in members],
                "points": int(len(steps)),
                "first_step": int(steps[0]),
                "last_step": int(steps[-1]),
                "variant": variant,
                "output_csv": str(output.as_posix()),
            }
            print(f"[official-gym-v2] {env_name}: 5 seeds, {len(steps)} points -> {output}")

    manifest_path = args.output_dir.parent / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"[official-gym-v2] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
