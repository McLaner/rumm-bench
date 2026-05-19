import json
import random
from pathlib import Path

DATA_FILE = Path("dataset_spatial_ru/data.jsonl")
SAMPLE_SIZE = 10
RANDOM_SEED = 0

examples = [json.loads(line) for line in DATA_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]

random.seed(RANDOM_SEED)
sample = random.sample(examples, min(SAMPLE_SIZE, len(examples)))

for i, ex in enumerate(sample, 1):
    print("-" * 60)
    print(f"[{i}]")
    print(f"  Caption: {ex['meta']['original_caption']}")
    print(f"  Q (ru):  {ex['inputs']['question']}")
    print(f"  A (ru):  {ex['outputs']}")

print(f"{'─' * 60}")
