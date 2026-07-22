"""Extract the SAC mean and min-max envelope from Figure 1's vector PDFs.

The source PDFs are the individual benchmark panels shipped in the official
arXiv v2 TeX source.  This reads PDF path coordinates; it does not sample
pixels or use hand-picked anchor points.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:
    from pypdf import PdfReader
    from pypdf.generic import ContentStream
except ImportError as error:  # pragma: no cover - exercised only on missing optional dependency
    raise SystemExit(
        "pypdf is required only to regenerate the paper reference CSVs. "
        "Install it with `python -m pip install pypdf`."
    ) from error


ARXIV_SOURCE_URL = "https://arxiv.org/src/1801.01290v2"
SAC_ORANGE = (1.0, 0.4980392157, 0.0549019608)
X_LEFT = 44.2368
X_RIGHT = 248.832


@dataclass(frozen=True)
class Panel:
    pdf_name: str
    paper_env: str
    max_steps: int
    y_zero: float
    y_tick_delta_pdf: float
    y_tick_delta_return: float


PANELS: Dict[str, Panel] = {
    "Hopper-v5": Panel("hopper.pdf", "Hopper-v1", 1_000_000, 38.056659, 36.105035, 1_000.0),
    "Walker2d-v5": Panel("walker.pdf", "Walker2d-v1", 1_000_000, 29.0304, 25.5744, 1_000.0),
    "HalfCheetah-v5": Panel("half-cheetah.pdf", "HalfCheetah-v1", 3_000_000, 37.5552, 42.624, 5_000.0),
    "Ant-v5": Panel("ant.pdf", "Ant-v1", 3_000_000, 48.2112, 38.3616, 2_000.0),
    "Humanoid-v5": Panel("humanoid-gym.pdf", "Humanoid-v1", 10_000_000, 33.1776, 33.1776, 2_000.0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("reference") / "paper_figure1_vector" / "source_pdfs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reference") / "paper_figure1_vector" / "data",
    )
    return parser.parse_args()


def _color_matches(actual: Sequence[float], expected: Sequence[float]) -> bool:
    return len(actual) == len(expected) and np.allclose(actual, expected, atol=1e-7)


def _read_colored_paths(pdf_path: Path) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    reader = PdfReader(pdf_path)
    if len(reader.pages) != 1:
        raise ValueError(f"Expected a one-page panel PDF: {pdf_path}")
    content = ContentStream(reader.pages[0].get_contents(), reader)

    state = {"stroke": (0.0,), "fill": (0.0,)}
    stack: List[dict] = []
    current_path: List[Tuple[float, float]] = []
    stroke_candidates: List[List[Tuple[float, float]]] = []
    fill_candidates: List[List[Tuple[float, float]]] = []

    for operands, operator in content.operations:
        op = operator.decode("latin1")
        if op == "q":
            stack.append(deepcopy(state))
        elif op == "Q":
            state = stack.pop()
        elif op in {"RG", "G"}:
            state["stroke"] = tuple(float(value) for value in operands)
        elif op in {"rg", "g"}:
            state["fill"] = tuple(float(value) for value in operands)
        elif op in {"m", "l"}:
            current_path.append((float(operands[0]), float(operands[1])))
        elif op in {"c", "v", "y"}:
            # These panels use straight line segments for data. Keep the curve
            # endpoint as a safe fallback for a differently encoded export.
            current_path.append((float(operands[-2]), float(operands[-1])))
        elif op == "re":
            x, y, width, height = map(float, operands)
            current_path.extend(((x, y), (x + width, y + height)))
        elif op in {"S", "s"}:
            if _color_matches(state["stroke"], SAC_ORANGE):
                stroke_candidates.append(current_path.copy())
            current_path = []
        elif op in {"f", "F", "f*", "B", "B*", "b", "b*"}:
            if _color_matches(state["fill"], SAC_ORANGE):
                fill_candidates.append(current_path.copy())
            current_path = []
        elif op == "n":
            current_path = []

    if not stroke_candidates or not fill_candidates:
        raise ValueError(f"Could not find the yellow SAC paths in {pdf_path}")
    return max(stroke_candidates, key=len), max(fill_candidates, key=len)


def _x_to_steps(x: float, max_steps: int) -> float:
    return (x - X_LEFT) * max_steps / (X_RIGHT - X_LEFT)


def _y_to_return(y: float, panel: Panel) -> float:
    return (y - panel.y_zero) * panel.y_tick_delta_return / panel.y_tick_delta_pdf


def _deduplicate_mean(
    points: Iterable[Tuple[float, float]], panel: Panel
) -> Tuple[np.ndarray, np.ndarray]:
    by_step: Dict[int, List[float]] = {}
    # Keep a one-evaluation margin outside the visible axes so interpolation at
    # the right boundary reproduces the clipped PDF line exactly.
    margin = panel.max_steps / 1000
    for x, y in points:
        step = _x_to_steps(x, panel.max_steps)
        if -margin <= step <= panel.max_steps + margin:
            by_step.setdefault(int(round(step)), []).append(_y_to_return(y, panel))
    steps = np.asarray(sorted(by_step), dtype=np.int64)
    returns = np.asarray([np.mean(by_step[int(step)]) for step in steps], dtype=np.float64)
    if len(steps) < 10:
        raise ValueError(f"Too few SAC mean points extracted from {panel.pdf_name}: {len(steps)}")
    return steps, returns


def _extract_band(
    points: Iterable[Tuple[float, float]], panel: Panel
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_step: Dict[int, List[float]] = {}
    for x, y in points:
        step = int(round(_x_to_steps(x, panel.max_steps)))
        if 0 <= step <= panel.max_steps:
            by_step.setdefault(step, []).append(_y_to_return(y, panel))

    steps: List[int] = []
    minimum: List[float] = []
    maximum: List[float] = []
    for step in sorted(by_step):
        values = by_step[step]
        if len(values) >= 2:
            steps.append(step)
            minimum.append(min(values))
            maximum.append(max(values))
    if len(steps) < 10:
        raise ValueError(f"Too few SAC band points extracted from {panel.pdf_name}: {len(steps)}")
    return np.asarray(steps), np.asarray(minimum), np.asarray(maximum)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_panel(pdf_path: Path, panel: Panel, output_path: Path) -> dict:
    mean_path, band_path = _read_colored_paths(pdf_path)
    mean_steps, mean_returns = _deduplicate_mean(mean_path, panel)
    steps, minimum, maximum = _extract_band(band_path, panel)
    mean = np.interp(steps, mean_steps, mean_returns)

    # The plotted mean should be contained by the five-seed min-max envelope.
    tolerance = 1.0
    violations = int(np.sum((mean < minimum - tolerance) | (mean > maximum + tolerance)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "mean_return", "min_return", "max_return"))
        writer.writerows(
            (int(step), f"{avg:.6f}", f"{low:.6f}", f"{high:.6f}")
            for step, avg, low, high in zip(steps, mean, minimum, maximum)
        )

    return {
        "paper_environment": panel.paper_env,
        "source_pdf": str(pdf_path.as_posix()),
        "source_pdf_sha256": _sha256(pdf_path),
        "output_csv": str(output_path.as_posix()),
        "points": int(len(steps)),
        "first_step": int(steps[0]),
        "last_step": int(steps[-1]),
        "mean_outside_band_points": violations,
    }


def main() -> None:
    args = parse_args()
    manifest = {
        "source": ARXIV_SOURCE_URL,
        "paper": "arXiv:1801.01290v2",
        "extraction": "PDF vector paths; SAC yellow RGB path; no pixel digitization",
        "figure_semantics": "mean and min-max over five seeds; one evaluation rollout every 1000 environment steps",
        "panels": {},
    }
    for env_name, panel in PANELS.items():
        source = args.source_dir / panel.pdf_name
        if not source.exists():
            raise FileNotFoundError(f"Missing arXiv panel PDF: {source}")
        output = args.output_dir / f"{env_name}.csv"
        result = extract_panel(source, panel, output)
        manifest["panels"][env_name] = result
        print(f"[paper-vector] {env_name}: {result['points']} points -> {output}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir.parent / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"[paper-vector] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
