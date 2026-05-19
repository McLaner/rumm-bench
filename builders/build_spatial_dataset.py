import json
import os
import random
import ssl
import time
import urllib.request
from pathlib import Path

import anthropic
import requests
from datasets import load_dataset
from tqdm import tqdm


SAMPLE_SIZE = 1000
BATCH_SIZE = 20
RANDOM_SEED = 42
OUTPUT_DIR = Path("dataset_spatial_ru")
OUTPUT_FILE = OUTPUT_DIR / "data.jsonl"
IMAGES_DIR = OUTPUT_DIR / "images"

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

ssl_ctx = ssl.create_default_context()
ssl_ctx.check_hostname = False
ssl_ctx.verify_mode = ssl.CERT_NONE


def convert_batch(items: list[dict]) -> list[dict]:
    batch_json = json.dumps(items, ensure_ascii=False, indent=2)

    prompt = f"""Ты получаешь список английских описаний пространственных отношений между объектами на изображении.
Каждое описание имеет вид: "Объект A [пространственное отношение] Объект B" (например: "The bed is to the right of the bench").

Для каждого элемента сгенерируй:
1. Короткий вопрос на русском о пространственном расположении (question_ru)
2. Краткий ответ на русском — только название объекта A (answer_ru)

Правила:
- Вопрос должен спрашивать о расположении объекта A относительно объекта B
- Ответ — только название объекта A, без пояснений (1-3 слова)
- Переводи естественно, как носитель языка
- Имена собственные оставляй как есть

Примеры:
- "The bed is to the right of the bench" → question_ru: "Что находится справа от скамейки?", answer_ru: "кровать"
- "A cat is above the table" → question_ru: "Что находится над столом?", answer_ru: "кошка"
- "The car is in front of the building" → question_ru: "Что находится перед зданием?", answer_ru: "машина"

Входные данные:
{batch_json}

Верни только JSON массив с полями idx, question_ru, answer_ru. Без ```json и без пояснений."""

    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}]
    )

    response_text = message.content[0].text.strip()

    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        if "```" in response_text:
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
            return json.loads(response_text.strip())
        raise


def download_image(url: str, image_path: Path) -> bool:
    if image_path.exists():
        return True
    try:
        resp = requests.get(url, timeout=10, verify=False)
        resp.raise_for_status()
        image_path.write_bytes(resp.content)
        return True
    except Exception:
        return False


def format_example(
    example: dict,
    question_ru: str,
    answer_ru: str,
    image_filename: str,
    idx: int,
) -> dict:
    return {
        "instruction": (
            "Внимательно посмотри на изображение <image> и ответь на вопрос.\n"
            "Отвечай кратко — одним словом или короткой фразой, без пояснений.\n"
            "Вопрос: {question}"
        ),
        "inputs": {
            "image": f"images/{image_filename}",
            "question": question_ru,
        },
        "outputs": [answer_ru],
        "meta": {
            "id": idx,
            "source": "visual-spatial-reasoning",
            "original_caption": example["caption"],
            "relation": example.get("relation", ""),
            "image_link": example.get("image_link", ""),
        },
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    IMAGES_DIR.mkdir(exist_ok=True)

    url = "https://github.com/cambridgeltl/visual-spatial-reasoning/raw/master/data/splits/random/train.jsonl"
    with urllib.request.urlopen(url, context=ssl_ctx) as r:
        all_examples = [json.loads(line) for line in r]

    positive = [ex for ex in all_examples if ex["label"] == 1]

    random.seed(RANDOM_SEED)
    sampled = random.sample(positive, min(SAMPLE_SIZE, len(positive)))

    to_convert = [
        {"idx": i, "caption": ex["caption"]}
        for i, ex in enumerate(sampled)
    ]

    batches = [
        to_convert[i:i + BATCH_SIZE]
        for i in range(0, len(to_convert), BATCH_SIZE)
    ]

    converted_map = {}

    for batch_num, batch in enumerate(tqdm(batches, desc="Converting")):
        try:
            results = convert_batch(batch)
            for item in results:
                converted_map[item["idx"]] = {
                    "question_ru": item["question_ru"],
                    "answer_ru": item["answer_ru"],
                }
        except Exception as e:
            print(f"\nError in batch {batch_num}: {e}")

        time.sleep(0.5)

    results = []
    skipped = 0

    for i, example in enumerate(tqdm(sampled, desc="Building")):
        if i not in converted_map:
            skipped += 1
            continue

        image_filename = f"{i:05d}.jpg"
        image_path = IMAGES_DIR / image_filename

        if not download_image(example["image_link"], image_path):
            print(f"\nFailed to download image {i}: {example['image_link']}")
            skipped += 1
            continue

        conversion = converted_map[i]
        formatted = format_example(
            example=example,
            question_ru=conversion["question_ru"],
            answer_ru=conversion["answer_ru"],
            image_filename=image_filename,
            idx=i,
        )
        results.append(formatted)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(results)}, skipped {skipped} -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
