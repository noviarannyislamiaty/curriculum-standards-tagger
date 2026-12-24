"""Coverage gap report: items per (objective x Bloom level) and a heatmap PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .standards import Framework  # noqa: E402
from .text import BLOOM_ORDER  # noqa: E402


def coverage_matrix(df: pd.DataFrame, framework: Framework, objective_col: str = "objective",
                    bloom_col: str = "bloom") -> pd.DataFrame:
    """Counts per objective (rows, framework order) x Bloom level (columns, Bloom order).

    Objectives/levels with no items appear as zeros, so gaps are never hidden.
    """
    counts = df.groupby([objective_col, bloom_col]).size().unstack(fill_value=0)
    return counts.reindex(index=framework.codes, columns=BLOOM_ORDER, fill_value=0).astype(int)


def coverage_gaps(matrix: pd.DataFrame, min_items: int = 2) -> pd.DataFrame:
    """Long table of (objective, bloom) cells with fewer than `min_items` items."""
    rows = []
    for code in matrix.index:
        for level in matrix.columns:
            n = int(matrix.loc[code, level])
            if n < min_items:
                rows.append({"objective": code, "bloom": level, "items": n, "needed": min_items - n})
    return pd.DataFrame(rows, columns=["objective", "bloom", "items", "needed"])


def coverage_summary(matrix: pd.DataFrame, min_items: int = 2) -> dict:
    gaps = coverage_gaps(matrix, min_items)
    cells = matrix.size
    return {
        "cells": int(cells),
        "gap_cells": int(len(gaps)),
        "empty_cells": int((matrix.values == 0).sum()),
        "items_needed": int(gaps["needed"].sum()) if len(gaps) else 0,
        "pct_cells_covered": float(1 - len(gaps) / cells) if cells else 0.0,
        "objectives_with_any_gap": int(gaps["objective"].nunique()) if len(gaps) else 0,
    }


def plot_coverage_heatmap(matrix: pd.DataFrame, path: str | Path, min_items: int = 2,
                          title: str = "Item coverage by learning objective and Bloom level") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = matrix.values
    fig_h = max(6, 0.24 * len(matrix) + 1.8)
    fig, ax = plt.subplots(figsize=(7.6, fig_h), dpi=130)
    vmax = max(1, int(data.max()))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            n = int(data[i, j])
            gap = n < min_items
            if gap:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////",
                                           edgecolor="#b4232c", linewidth=0))
            color = "white" if n > 0.6 * vmax else "#1f1f1f"
            ax.text(j, i, str(n), ha="center", va="center", fontsize=7,
                    color="#b4232c" if gap else color, fontweight="bold" if gap else "normal")
    ax.set_xticks(range(data.shape[1]), matrix.columns, fontsize=8)
    ax.set_yticks(range(data.shape[0]), matrix.index, fontsize=7)
    ax.xaxis.tick_top()
    ax.set_title(f"{title}\n(hatched red = fewer than {min_items} items: coverage gap)", fontsize=9, pad=24)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("items in bank", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
