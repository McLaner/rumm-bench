import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import anthropic
from datasets import load_dataset
from tqdm import tqdm


SAMPLE_SIZE = 1000
BATCH_SIZE = 20
RANDOM_SEED = 42
OUTPUT_DIR = Path("dataset_okvqa_ru")
OUTPUT_FILE = OUTPUT_DIR / "data.jsonl"
IMAGES_DIR = OUTPUT_DIR / "images"

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


def get_majority_answer(answers: list[str]) -> str:
    return Counter(answers).most_common(1)[0][0]


def get_unique_answers(answers: list[str]) -> list[str]:
    return [ans for ans, _ in Counter(answers).most_common()]


def translate_batch(items: list[dict]) -> list[dict]:
    batch_json = json.dumps(items, ensure_ascii=False, indent=2)

    prompt = f"""Переведи следующий JSON с английского на русский язык.
Переводи только значения полей "question" и каждый элемент массива "answers".
Не изменяй структуру JSON, не добавляй пояснений.
Верни только валидный JSON массив с теми же полями, но добавь поля "question_ru" и "answers_ru".

Правила перевода:
- Переводи естественно, как носитель языка
- Короткие ответы (1-3 слова) оставляй краткими
- Не добавляй артикли и лишние слова
- Числа и имена собственные оставляй как есть

Входные данные:
{batch_json}

Верни только JSON массив, без ```json и без пояснений."""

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


def save_image(example: dict, image_path: Path) -> None:
    if not image_path.exists():
        image = example["image"]
        image.save(image_path, format="JPEG", quality=95)


def format_example(
    example: dict,
    question_ru: str,
    answers_ru: list[str],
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
        "outputs": answers_ru,
        "meta": {
            "id": idx,
            "source": "OK-VQA",
            "original_question": example["question"],
            "original_answers": get_unique_answers(list(example["answers"])),
            "question_type": example.get("question_type", ""),
            "image_id": example.get("image_id", ""),
        },
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    IMAGES_DIR.mkdir(exist_ok=True)

    dataset = load_dataset("Multimodal-Fatima/OK-VQA_train", split="train")

    random.seed(RANDOM_SEED)
    indices = random.sample(range(len(dataset)), SAMPLE_SIZE)
    sampled = dataset.select(indices)

    to_translate = []
    for i, example in enumerate(sampled):
        answers_raw = list(example["answers"])
        unique_answers = get_unique_answers(answers_raw)
        to_translate.append({
            "idx": i,
            "question": example["question"],
            "answers": unique_answers[:5],
        })

    batches = [
        to_translate[i:i + BATCH_SIZE]
        for i in range(0, len(to_translate), BATCH_SIZE)
    ]

    translated_map = {}

    for batch_num, batch in enumerate(tqdm(batches, desc="Translating")):
        try:
            results = translate_batch(batch)
            for item in results:
                answers_ru = list(dict.fromkeys(item["answers_ru"]))
                translated_map[item["idx"]] = {
                    "question_ru": item["question_ru"],
                    "answers_ru": answers_ru,
                }
        except Exception as e:
            print(f"\nError in batch {batch_num}: {e}")

        time.sleep(0.5)

    results = []
    skipped = 0

    for i, example in enumerate(tqdm(sampled, desc="Building")):
        if i not in translated_map:
            skipped += 1
            continue

        translation = translated_map[i]

        image_filename = f"{i:05d}.jpg"
        image_path = IMAGES_DIR / image_filename
        try:
            save_image(example, image_path)
        except Exception as e:
            print(f"\nFailed to save image {i}: {e}")
            skipped += 1
            continue

        formatted = format_example(
            example=example,
            question_ru=translation["question_ru"],
            answers_ru=translation["answers_ru"],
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
