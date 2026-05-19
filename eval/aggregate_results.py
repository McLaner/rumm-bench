"""Aggregate per-model results JSONLs into a leaderboard with slice breakdowns."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
import math


def load(paths: list[Path]) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = defaultdict(list)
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
            by_model[row["model"]].append(row)
    return by_model


def ci95(scores: list[float]) -> float:
    n = len(scores)
    if n < 2:
        return float("nan")
    p = mean(scores)
    return 1.96 * math.sqrt(p * (1 - p) / n)


def fmt_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument(
        "--slice-by", nargs="+",
        default=["document_type", "difficulty", "element_type"],
    )
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    by_model = load(args.files)
    if not by_model:
        print("No results loaded.")
        return

    rows = []
    for model, rs in by_model.items():
        scores = [r["score"] for r in rs]
        rows.append({
            "model": model,
            "mean": mean(scores),
            "ci": ci95(scores),
            "n": len(scores),
            "avg_latency_s": mean(r.get("elapsed_s", 0.0) for r in rs),
        })
    rows.sort(key=lambda r: -r["mean"])

    print("# Leaderboard\n")
    print(fmt_table(
        ["Model", "Score", "±95% CI", "N", "Avg latency (s)"],
        [[r["model"], f"{r['mean']:.3f}", f"{r['ci']:.3f}", r["n"], f"{r['avg_latency_s']:.1f}"]
         for r in rows],
    ))

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["model", "mean", "ci", "n", "avg_latency_s"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nCSV written: {args.csv}")

    for slice_key in args.slice_by:
        slice_vals: list = sorted(
            {r["meta"].get(slice_key) for rs in by_model.values() for r in rs
             if r["meta"].get(slice_key) is not None},
            key=str,
        )
        if not slice_vals:
            continue

        print(f"\n## Breakdown by `{slice_key}`\n")
        headers = ["Model"] + [str(v) for v in slice_vals]
        out_rows = []
        for r in rows:
            model = r["model"]
            cells = [model]
            for v in slice_vals:
                vals = [x["score"] for x in by_model[model] if x["meta"].get(slice_key) == v]
                cells.append(f"{mean(vals):.3f} (n={len(vals)})" if vals else "—")
            out_rows.append(cells)
        print(fmt_table(headers, out_rows))


if __name__ == "__main__":
    main()
