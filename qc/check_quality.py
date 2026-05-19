import json
import random
from pathlib import Path

DATA_FILE = Path("dataset_okvqa_ru/data.jsonl")
SAMPLE_SIZE = 10
RANDOM_SEED = 0

examples = [json.loads(line) for line in DATA_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]

random.seed(RANDOM_SEED)
sample = random.sample(examples, min(SAMPLE_SIZE, len(examples)))

for i, ex in enumerate(sample, 1):
    orig_q = ex["meta"]["original_question"]
    ru_q = ex["inputs"]["question"]
    orig_a = ex["meta"]["original_answers"]
    ru_a = ex["outputs"]

    print("-" * 60)
    print(f"[{i}]")
    print(f"  Q (en): {orig_q}")
    print(f"  Q (ru): {ru_q}")
    print(f"  A (en): {orig_a}")
    print(f"  A (ru): {ru_a}")

print(f"{'─' * 60}")
