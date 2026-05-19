"""Correlate this-benchmark scores against a MERA leaderboard CSV (model,mera_score)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load_our_scores(paths: list[Path]) -> dict[str, float]:
    by_model: dict[str, list[float]] = defaultdict(list)
    for p in paths:
        if not p.exists():
            print(f"  WARN: file not found: {p}")
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_model[row["model"]].append(row["score"])
    return {m: mean(s) for m, s in by_model.items() if s}


def load_mera_scores(csv_path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                out[row["model"].strip()] = float(row["mera_score"])
            except (KeyError, ValueError):
                print(f"  WARN: bad row in {csv_path}: {row}")
    return out


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return float("nan")
    return num / (den_x * den_y)


def spearman(xs: list[float], ys: list[float]) -> float:
    def rank(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks
    return pearson(rank(xs), rank(ys))


def t_pvalue_approx(r: float, n: int) -> str:
    if n < 4 or abs(r) >= 1.0:
        return "n/a"
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    p = math.erfc(abs(t) / math.sqrt(2))
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--mera-csv", required=True, type=Path)
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()

    ours = load_our_scores(args.files)
    mera = load_mera_scores(args.mera_csv)

    overlap = sorted(set(ours) & set(mera))
    only_ours = sorted(set(ours) - set(mera))
    only_mera = sorted(set(mera) - set(ours))

    if only_ours:
        print(f"  WARN: in results but not in MERA CSV: {only_ours}")
    if only_mera:
        print(f"  WARN: in MERA CSV but no results found: {only_mera}")

    if len(overlap) < 2:
        print("\nNeed at least 2 models with both scores to correlate. "
              f"Overlap = {overlap}")
        return

    xs = [ours[m] for m in overlap]
    ys = [mera[m] for m in overlap]

    print("| Model | This benchmark | MERA | delta |")
    print("|---|---|---|---|")
    for m, x, y in zip(overlap, xs, ys):
        print(f"| {m} | {x:.3f} | {y:.3f} | {x - y:+.3f} |")

    r = pearson(xs, ys)
    rho = spearman(xs, ys)
    n = len(overlap)

    print(f"\nn={n}")
    print(f"Pearson  r   = {r:+.3f}  (two-tailed p ~ {t_pvalue_approx(r, n)})")
    print(f"Spearman rho = {rho:+.3f}  (two-tailed p ~ {t_pvalue_approx(rho, n)})")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot.")
            return
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(ys, xs, s=80, alpha=0.7)
        for m, x, y in zip(overlap, xs, ys):
            ax.annotate(m.split("/")[-1], (y, x), fontsize=8,
                        xytext=(5, 5), textcoords="offset points")
        lo = min(min(xs), min(ys)) - 0.05
        hi = max(max(xs), max(ys)) + 0.05
        ax.plot([lo, hi], [lo, hi], "k--", alpha=0.3, label="y = x")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("MERA score")
        ax.set_ylabel("This benchmark score")
        ax.set_title(f"r = {r:+.3f}, rho = {rho:+.3f}, n = {n}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"\nScatter plot saved: {args.plot}")


if __name__ == "__main__":
    main()
