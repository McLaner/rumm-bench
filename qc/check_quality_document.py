import json
import random
import subprocess
import sys
from pathlib import Path

DATA_FILE = Path("dataset_document_ru/data.jsonl")
DATASET_DIR = DATA_FILE.parent
SAMPLE_SIZE = 10
RANDOM_SEED = 0


def open_image(path: Path) -> None:
    if not path.exists():
        print(f"  [missing image] {path}")
        return
    if sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    elif sys.platform.startswith("linux"):
        subprocess.run(["xdg-open", str(path)], check=False)
    elif sys.platform == "win32":
        subprocess.run(["cmd", "/c", "start", "", str(path)], check=False)


examples = [
    json.loads(line)
    for line in DATA_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

random.seed(RANDOM_SEED)
sample = random.sample(examples, min(SAMPLE_SIZE, len(examples)))

print(f"{len(examples)} examples, reviewing {len(sample)}\n")

for i, ex in enumerate(sample, 1):
    m = ex["meta"]
    img_path = DATASET_DIR / ex["inputs"]["image"]

    print("-" * 60)
    print(f"[{i}/{len(sample)}]  id={m['id']}  diff={m['difficulty']}  type={m['element_type']}")
    print(f"  PDF:  {m['original_pdf']} (p. {m['page_number']})")
    print(f"  Img:  {img_path}")
    print(f"  Q:    {ex['inputs']['question']}")
    print(f"  A:    {ex['outputs'][0]}")

    open_image(img_path)
    try:
        input("\n  [Enter for next, Ctrl-C to quit] ")
    except (KeyboardInterrupt, EOFError):
        print()
        break

print("-" * 60)
