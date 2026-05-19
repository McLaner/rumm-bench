#!/usr/bin/env bash
set -u

MODELS=(
  "openai/gpt-5.4-mini"
  "anthropic/claude-haiku-4.5"
  "google/gemini-3.1-flash-lite"
  "google/gemma-4-31b-it"
  "qwen/qwen3-vl-235b-a22b-instruct"
)
DATASETS=("OK-VQA" "Memes" "Spatial" "Hallucination" "Document")

mkdir -p results logs

for model in "${MODELS[@]}"; do
  safe="${model//\//_}"
  for ds in "${DATASETS[@]}"; do
    out="results/${safe}__${ds}.jsonl"
    log="logs/${safe}__${ds}.log"
    echo "[$model | $ds] -> $out"
    python eval/run_eval.py --dataset "$ds" --model "$model" --output "$out" 2>&1 | tee "$log"
  done
done

python eval/aggregate_results.py results/*.jsonl --csv leaderboard.csv
