"""Aggregate reproduction seeds and compare them with source-backed SAC data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_config import ENV_CONFIGS
from paper_reference import load_official_gym_v2_reference, load_paper_vector_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs") / "paper_sac_v1")
    parser.add_argument("--env", choices=("all", *ENV_CONFIGS), default="all")
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--reference",
        choices=("paper-vector", "official-gym-v2", "none"),
        default="paper-vector",
        help=(
            "paper-vector is the exact Figure 1 vector path. official-gym-v2 is the separate "
            "automatic-temperature archive linked from the authors' README."
        ),
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=21,
        help="Centered rolling-mean window for the reproduction curve; 1 disables smoothing.",
    )
    return parser.parse_args()


def load_seed(path: Path, max_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    data = np.atleast_1d(data)
    steps = np.asarray(data["step"], dtype=np.int64)
    returns = np.asarray(data["mean_return"], dtype=np.float64)
    keep = steps <= max_steps
    return steps[keep], returns[keep]


def aggregate(env_dir: Path, max_steps: int, smooth_window: int):
    runs = []
    seed_paths = sorted(env_dir.glob("seed_*/evaluations.csv"))
    for path in seed_paths:
        steps, returns = load_seed(path, max_steps)
        if len(steps):
            runs.append((steps, returns))
    if not runs:
        raise FileNotFoundError(f"No seed_*/evaluations.csv files under {env_dir}")

    grid = np.unique(np.concatenate([steps for steps, _ in runs]))
    aligned_raw = [
        np.interp(grid, steps, returns, left=np.nan, right=np.nan) for steps, returns in runs
    ]
    aligned_smoothed = [
        np.interp(
            grid,
            steps,
            rolling_mean(returns, smooth_window),
            left=np.nan,
            right=np.nan,
        )
        for steps, returns in runs
    ]
    raw_values = np.stack(aligned_raw)
    smoothed_values = np.stack(aligned_smoothed)
    return (
        grid,
        np.nanmean(raw_values, axis=0),
        np.nanmean(smoothed_values, axis=0),
        np.nanmin(smoothed_values, axis=0),
        np.nanmax(smoothed_values, axis=0),
        len(runs),
    )


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    window = min(int(window), len(values))
    kernel = np.ones(window, dtype=np.float64)
    finite = np.isfinite(values)
    sums = np.convolve(np.where(finite, values, 0.0), kernel, mode="same")
    counts = np.convolve(finite.astype(np.float64), kernel, mode="same")
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)


def get_reference(env_name: str, kind: str):
    if kind == "paper-vector":
        return {
            **load_paper_vector_reference(env_name),
            "label": "paper SAC mean (arXiv vector)",
            "band_label": "paper min-max (5 seeds)",
            "title": f"paper {ENV_CONFIGS[env_name].paper_env_name}",
            "note": "exact plotted vector data; Gym-v1/MuJoCo-1.31 versus Gymnasium-v5/MuJoCo-3.10",
        }
    if kind == "official-gym-v2":
        return {
            **load_official_gym_v2_reference(env_name),
            "label": "authors' Gym-v2 auto-temperature mean",
            "band_label": "authors' Gym-v2 min-max (5 seeds)",
            "title": "authors' separate Gym-v2 benchmark",
            "note": "target_entropy=auto and reward_scale=1; not the fixed-temperature Figure 1 experiment",
        }
    return None


def plot_environment(
    env_name: str,
    run_root: Path,
    output_dir: Path,
    max_steps: int,
    reference_kind: str,
    smooth_window: int,
) -> Dict[str, object]:
    steps, raw_mean, smoothed, minimum, maximum, seeds = aggregate(
        run_root / env_name, max_steps, smooth_window
    )
    reference = get_reference(env_name, reference_kind)
    reference_curve = None
    if reference is not None:
        reference_curve = reference["mean"]
        if reference_kind == "official-gym-v2" and smooth_window > 1:
            reference_curve = rolling_mean(reference_curve, smooth_window)

    reference_at_last = float("nan")
    final_ratio = float("nan")
    nrmse = float("nan")
    if reference is not None:
        ref_steps = reference["steps"]
        ref_mean = reference_curve
        valid = (
            np.isfinite(smoothed)
            & (steps >= ref_steps[0])
            & (steps <= ref_steps[-1])
            & (steps > 0)
        )
        if np.any(valid):
            ref_at_steps = np.interp(steps[valid], ref_steps, ref_mean)
            ref_range = max(float(np.ptp(ref_at_steps)), 1.0)
            nrmse = float(np.sqrt(np.mean((smoothed[valid] - ref_at_steps) ** 2)) / ref_range)
        reference_at_last = float(np.interp(steps[-1], ref_steps, ref_mean))
        final_ratio = float(smoothed[-1] / reference_at_last) if reference_at_last else float("nan")

    fig, axis = plt.subplots(figsize=(9, 5.5))
    if smooth_window > 1:
        approximate_ksteps = smooth_window
        reproduction_label = (
            f"reproduction moving mean (~{approximate_ksteps}k steps, "
            f"{seeds} seed{'s' if seeds != 1 else ''})"
        )
    else:
        reproduction_label = f"reproduction ({seeds} seed{'s' if seeds != 1 else ''})"
    axis.plot(steps / 1e6, smoothed, color="#1f77b4", linewidth=2, label=reproduction_label)
    if seeds > 1:
        axis.fill_between(
            steps / 1e6,
            minimum,
            maximum,
            color="#1f77b4",
            alpha=0.14,
            label="reproduction moving min-max across seeds",
        )

    if reference is not None:
        ref_steps = reference["steps"]
        mask = ref_steps <= max_steps
        axis.fill_between(
            ref_steps[mask] / 1e6,
            reference["minimum"][mask],
            reference["maximum"][mask],
            color="#ff7f0e",
            alpha=0.18,
            label=reference["band_label"],
        )
        if reference_kind == "official-gym-v2" and smooth_window > 1:
            axis.plot(
                ref_steps[mask] / 1e6,
                reference["mean"][mask],
                color="#ff7f0e",
                linewidth=0.8,
                alpha=0.25,
                label="authors' Gym-v2 raw 5-seed mean",
            )
            reference_label = f"authors' Gym-v2 rolling mean ({smooth_window} evals)"
        else:
            reference_label = reference["label"]
        axis.plot(
            ref_steps[mask] / 1e6,
            reference_curve[mask],
            color="#ff7f0e",
            linewidth=2,
            label=reference_label,
        )

    axis.set_xlabel("million environment steps")
    axis.set_ylabel("deterministic evaluation return")
    comparison = reference["title"] if reference is not None else "no external reference"
    axis.set_title(f"SAC-v1 reproduction: {env_name} vs {comparison}")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=9)
    fig.tight_layout()
    output_path = output_dir / f"{env_name}_comparison.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    tail = min(10, len(raw_mean))
    return {
        "environment": env_name,
        "reproduction_seeds": seeds,
        "last_step": int(steps[-1]),
        "reproduction_last_10_mean_return": float(np.nanmean(raw_mean[-tail:])),
        "reference_kind": reference_kind,
        "reference_return_at_last_step": reference_at_last,
        "smoothed_final_return_ratio": final_ratio,
        "smoothed_curve_nrmse_by_reference_range": nrmse,
        "important_note": reference["note"] if reference is not None else "no external reference",
        "plot": str(output_path.resolve()),
    }


def main() -> None:
    args = parse_args()
    if args.smooth_window < 1:
        raise ValueError("--smooth-window must be at least 1")
    output_dir = args.output_dir or args.run_root / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    envs = list(ENV_CONFIGS) if args.env == "all" else [args.env]
    summaries: List[Dict[str, object]] = []
    for env_name in envs:
        try:
            summary = plot_environment(
                env_name,
                args.run_root,
                output_dir,
                args.max_steps,
                args.reference,
                args.smooth_window,
            )
        except FileNotFoundError as error:
            print(f"[skip] {error}")
            continue
        summaries.append(summary)
        print(summary)

    if summaries:
        with (output_dir / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)


if __name__ == "__main__":
    main()
