import base64
import json
import os
import random
import shutil
import time
from pathlib import Path

import anthropic
from tqdm import tqdm


SAMPLE_SIZE = 1000
RANDOM_SEED = 42
SOURCE_DIR = Path("dataset_okvqa_ru")
SOURCE_JSONL = SOURCE_DIR / "data.jsonl"
SOURCE_IMAGES = SOURCE_DIR / "images"
OUTPUT_DIR = Path("dataset_hallucination_ru")
OUTPUT_FILE = OUTPUT_DIR / "data.jsonl"
OUTPUT_IMAGES = OUTPUT_DIR / "images"
REQUEST_DELAY = 0.3

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


def encode_image(image_path: Path) -> str:
    return base64.standard_b64encode(image_path.read_bytes()).decode("utf-8")


def generate_hallucination(image_path: Path) -> dict:
    image_data = encode_image(image_path)

    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_data,
                    },
                },
                {
                    "type": "text",
                    "text": """Посмотри на изображение и выполни два шага.

Шаг 1. Перечисли 3-5 основных объектов, которые ЕСТЬ на изображении.

Шаг 2. Придумай один вопрос на русском языке об объекте, которого НЕТ на изображении.
Вопрос должен звучать естественно, как будто спрашивающий не уверен есть ли объект.
Например: "Есть ли на картинке зонтик?", "Какого цвета собака на фото?", "Виден ли на изображении велосипед?"

Верни только JSON без пояснений:
{
  "objects_present": ["объект1", "объект2", "объект3"],
  "hallucination_object": "объект которого нет",
  "question_ru": "вопрос об отсутствующем объекте"
}"""
                }
            ],
        }]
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


def format_example(
    source_example: dict,
    hallucination: dict,
    image_filename: str,
    idx: int,
) -> dict:
    hal_obj = hallucination["hallucination_object"]
    answer = f"на картинке нет {hal_obj}"

    return {
        "instruction": (
            "Внимательно посмотри на изображение <image> и ответь на вопрос.\n"
            "Отвечай кратко и честно. Если объекта нет на изображении, так и скажи.\n"
            "Вопрос: {question}"
        ),
        "inputs": {
            "image": f"images/{image_filename}",
            "question": hallucination["question_ru"],
        },
        "outputs": ["нет", answer],
        "meta": {
            "id": idx,
            "source": "OK-VQA+hallucination",
            "objects_present": hallucination["objects_present"],
            "hallucination_object": hal_obj,
            "original_image": source_example["inputs"]["image"],
            "original_question": source_example["inputs"]["question"],
        },
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_IMAGES.mkdir(exist_ok=True)

    all_examples = [
        json.loads(line)
        for line in SOURCE_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    random.seed(RANDOM_SEED)
    sampled = random.sample(all_examples, min(SAMPLE_SIZE, len(all_examples)))

    results = []
    skipped = 0

    for i, example in enumerate(tqdm(sampled, desc="Generating")):
        src_image_rel = example["inputs"]["image"]
        src_image_path = SOURCE_DIR / src_image_rel

        if not src_image_path.exists():
            skipped += 1
            continue

        image_filename = f"{i:05d}.jpg"
        dst_image_path = OUTPUT_IMAGES / image_filename

        try:
            hallucination = generate_hallucination(src_image_path)
        except Exception as e:
            print(f"\nError on example {i}: {e}")
            skipped += 1
            time.sleep(REQUEST_DELAY)
            continue

        if not dst_image_path.exists():
            shutil.copy2(src_image_path, dst_image_path)

        formatted = format_example(
            source_example=example,
            hallucination=hallucination,
            image_filename=image_filename,
            idx=i,
        )
        results.append(formatted)

        time.sleep(REQUEST_DELAY)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(results)}, skipped {skipped} -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
