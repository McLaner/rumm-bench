"""Batch evaluator. Headless counterpart to inference_app.py.

Talks to any OpenAI-compatible endpoint. Resumable: rerunning appends to the
same output and skips ids already present.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import anthropic
from openai import OpenAI

from inference_app import DATASETS, load_examples
from metrics import exact_match, judge_score


def encode_image(p: Path) -> str:
    return base64.standard_b64encode(p.read_bytes()).decode("utf-8")


def call_model(client: OpenAI, model: str, instruction: str, question: str, image_path: Path) -> str:
    prompt = instruction.replace("{question}", question).replace("<image>", "")
    image_data = encode_image(image_path)
    uses_new_tokens = any(model.startswith(p) for p in ("gpt-5", "o1", "o3", "o4"))
    kw = {"max_completion_tokens": 256} if uses_new_tokens else {"max_tokens": 256}
    resp = client.chat.completions.create(
        model=model, **kw,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}},
            {"type": "text", "text": prompt},
        ]}],
    )
    return resp.choices[0].message.content.strip()


def load_done_ids(output: Path) -> set[int]:
    if not output.exists():
        return set()
    done = set()
    for line in output.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            pass
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--delay", type=float, default=1.0)
    args = ap.parse_args()

    api_key = (
        args.api_key
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if not api_key:
        sys.exit("ERROR: --api-key or OPENROUTER_API_KEY / OPENAI_API_KEY env var required")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = DATASETS[args.dataset]
    dataset_path: Path = cfg["path"]
    metric: str = cfg["metric"]

    examples = load_examples(args.dataset, sample_size=10**9, split=args.split)
    examples.sort(key=lambda e: e["meta"]["id"])

    done = load_done_ids(args.output)
    pending = [e for e in examples if e["meta"]["id"] not in done]
    if args.max_examples is not None:
        pending = pending[: args.max_examples]

    print(
        f"Dataset: {args.dataset} | split filter: {args.split or cfg.get('split') or '(all)'} | "
        f"in split: {len(examples)} | already done: {len(done)} | pending: {len(pending)}"
    )
    if not pending:
        print("Nothing to do.")
        return

    oai = OpenAI(base_url=args.base_url.rstrip("/"), api_key=api_key)
    judge_client = None
    if metric == "judge":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ERROR: judge metric requires ANTHROPIC_API_KEY env var")
        judge_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    start = time.time()
    new_scores: list[float] = []

    with args.output.open("a", encoding="utf-8") as out_f:
        for i, ex in enumerate(pending, 1):
            eid = ex["meta"]["id"]
            instruction = ex["instruction"]
            question = ex["inputs"]["question"]
            image_path = dataset_path / ex["inputs"]["image"]
            refs = ex["outputs"]

            if not image_path.exists():
                print(f"[{i}/{len(pending)}] id={eid} SKIP missing image: {image_path}")
                continue

            t0 = time.time()
            try:
                prediction = call_model(oai, args.model, instruction, question, image_path)
            except Exception as e:
                print(f"[{i}/{len(pending)}] id={eid} ERROR: {e}")
                time.sleep(args.delay)
                continue

            if metric == "em":
                score = exact_match(prediction, refs)
            else:
                score = judge_score(question, prediction, refs, judge_client)

            new_scores.append(score)
            row = {
                "id": eid,
                "model": args.model,
                "dataset": args.dataset,
                "question": question,
                "reference": refs[0],
                "prediction": prediction,
                "score": score,
                "elapsed_s": round(time.time() - t0, 2),
                "meta": ex["meta"],
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()

            avg = sum(new_scores) / len(new_scores)
            elapsed = time.time() - start
            print(
                f"[{i}/{len(pending)}] id={eid} score={score:.1f} avg={avg:.3f} "
                f"t+{elapsed:.0f}s  Q: {question[:60]}"
            )
            time.sleep(args.delay)

    avg = sum(new_scores) / len(new_scores) if new_scores else 0.0
    print(
        f"\nDone. new_avg={avg:.3f}  new_n={len(new_scores)}  "
        f"total_rows_in_file={len(load_done_ids(args.output))}  "
        f"elapsed={time.time() - start:.0f}s"
    )


if __name__ == "__main__":
    main()
