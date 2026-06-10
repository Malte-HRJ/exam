from __future__ import annotations

import csv
import math
import os
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Iterable


def append_record(path: Path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = asdict(record)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def numeric_series(rows: list[dict], field: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(field, float("nan"))
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            values.append(float("nan"))
    return values


def moving_average(values: list[float], window: int = 25) -> list[float]:
    averages = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = [value for value in values[start : index + 1] if not math.isnan(value)]
        averages.append(float("nan") if not chunk else sum(chunk) / len(chunk))
    return averages


def mark_dqn_events(axis, xs: list, rows: list[dict]) -> None:
    best_so_far = -float("inf")
    marker_label_used = False
    win_label_used = False

    for x_value, row in zip(xs, rows):
        best_x = float(row.get("best_x", float("nan")))
        if not math.isnan(best_x) and best_x > best_so_far:
            best_so_far = best_x
            axis.axvline(
                x_value,
                color="tab:green",
                alpha=0.18,
                linewidth=1,
                label="new best x" if not marker_label_used else None,
            )
            marker_label_used = True

        if bool(row.get("did_win", False)):
            axis.axvline(
                x_value,
                color="gold",
                alpha=0.45,
                linewidth=1.5,
                label="win" if not win_label_used else None,
            )
            win_label_used = True


def save_plot(path: Path, records: Iterable, title: str, x_field: str) -> None:
    records = list(records)
    if not records:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / "matplotlib_cache"))
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [asdict(record) for record in records]
    xs = [row[x_field] for row in rows]
    is_dqn = "epsilon" in rows[0]
    is_distance_dqn = "selection_score" in rows[0]
    panel_count = 4 if is_distance_dqn else 3
    fig, axes = plt.subplots(panel_count, 1, figsize=(10, 10 if panel_count == 4 else 8), sharex=True)
    fig.suptitle(title)

    if is_distance_dqn:
        axes[0].plot(xs, numeric_series(rows, "best_score"), label="best score")
        axes[0].plot(xs, numeric_series(rows, "selection_score"), label="current score", alpha=0.7)
        axes[0].plot(xs, numeric_series(rows, "eval_score"), label="greedy eval score", linewidth=2)
        axes[0].set_ylabel("DQN Score")
    else:
        axes[0].plot(xs, numeric_series(rows, "best_fitness"), label="best fitness")
        axes[0].plot(xs, numeric_series(rows, "fitness"), label="current fitness")
        if "eval_fitness" in rows[0]:
            axes[0].plot(xs, numeric_series(rows, "eval_fitness"), label="greedy eval fitness")
        axes[0].set_ylabel("Fitness")
    axes[0].legend()

    current_x = numeric_series(rows, "x_pos")
    axes[1].plot(xs, numeric_series(rows, "best_x"), label="best x")
    axes[1].plot(xs, current_x, label="current x", alpha=0.55)
    if is_dqn:
        axes[1].plot(xs, moving_average(current_x, 25), label="current x avg 25", linewidth=2)
    if "eval_x" in rows[0]:
        axes[1].plot(xs, numeric_series(rows, "eval_x"), label="greedy eval x", linewidth=2)
    if is_distance_dqn:
        mark_dqn_events(axes[1], xs, rows)
    axes[1].set_ylabel("Pixels")
    axes[1].legend()

    if is_distance_dqn:
        axes[2].plot(xs, numeric_series(rows, "frames"), label="training frames", alpha=0.65)
        axes[2].plot(xs, numeric_series(rows, "eval_frames"), label="greedy eval frames", linewidth=2)
        axes[2].set_ylabel("Frames")
        reward_axis = axes[2].twinx()
        reward_axis.plot(xs, numeric_series(rows, "reward"), color="tab:purple", alpha=0.35, label="reward")
        reward_axis.set_ylabel("Reward")
        lines, labels = axes[2].get_legend_handles_labels()
        reward_lines, reward_labels = reward_axis.get_legend_handles_labels()
        axes[2].legend(lines + reward_lines, labels + reward_labels, loc="upper left")

        axes[3].plot(xs, numeric_series(rows, "epsilon"), label="epsilon")
        axes[3].plot(xs, numeric_series(rows, "loss"), label="loss")
        axes[3].set_xlabel(x_field.replace("_", " ").title())
        axes[3].legend()
    elif is_dqn:
        axes[2].plot(xs, numeric_series(rows, "epsilon"), label="epsilon")
        axes[2].plot(xs, numeric_series(rows, "loss"), label="loss")
        axes[2].set_xlabel(x_field.replace("_", " ").title())
        axes[2].legend()
    else:
        axes[2].plot(xs, numeric_series(rows, "avg_fitness"), label="average fitness")
        if "mutation_rate" in rows[0]:
            axes[2].plot(xs, numeric_series(rows, "mutation_rate"), label="mutation rate")
        if "mutation_scale" in rows[0]:
            axes[2].plot(xs, numeric_series(rows, "mutation_scale"), label="mutation scale")
        axes[2].set_xlabel(x_field.replace("_", " ").title())
        axes[2].legend()

    for axis in axes:
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
