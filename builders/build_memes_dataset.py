import json
import os
import random
import time
from pathlib import Path

import anthropic
from datasets import load_dataset
from tqdm import tqdm


SAMPLE_SIZE = 1000
BATCH_SIZE = 15
RANDOM_SEED = 42
OUTPUT_DIR = Path("dataset_memes_ru")
OUTPUT_FILE = OUTPUT_DIR / "data.jsonl"
IMAGES_DIR = OUTPUT_DIR / "images"

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


def generate_qa_from_descriptions(items: list[dict]) -> list[dict]:
    batch_json = json.dumps(items, ensure_ascii=False, indent=2)

    prompt = f"""У тебя есть описания мемов на русском языке.
Для каждого описания придумай ОДИН вопрос и ответ на него.

Правила:
- Если в описании упоминается текст, надпись или подпись на картинке — задай вопрос про этот текст. Например: "Что написано сверху?", "Как подписан персонаж?", "Что гласит надпись?"
- Если текста в описании нет — задай вопрос про содержание: "О чём этот мем?", "Что изображено на картинке?", "Что делает персонаж?"
- Вопрос должен быть коротким (до 10 слов)
- Ответ должен быть коротким (1-2 предложения максимум), взятым прямо из описания
- Не придумывай ничего лишнего — только то что есть в описании

Входные данные:
{batch_json}

Верни JSON массив. Для каждого элемента добавь поля "question" и "answer".
Верни только JSON, без ```json и пояснений."""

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
    question: str,
    answer: str,
    image_filename: str,
    idx: int,
) -> dict:
    return {
        "instruction": (
            "Внимательно посмотри на изображение <image> и ответь на вопрос.\n"
            "Отвечай кратко и точно.\n"
            "Вопрос: {question}"
        ),
        "inputs": {
            "image": f"images/{image_filename}",
            "question": question,
        },
        "outputs": [answer],
        "meta": {
            "id": idx,
            "source": "yaneivan/memes_caption",
            "original_description": example["label"],
            "dataset_type": "text_in_image",
        },
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    IMAGES_DIR.mkdir(exist_ok=True)

    dataset = load_dataset("yaneivan/memes_caption", split="train")

    text_keywords = [
        "написано", "надпись", "подпись", "подписан", "текст",
        "гласит", "слова", "буквы", "написан", "надписью"
    ]

    has_text = []
    no_text = []
    for i, example in enumerate(dataset):
        label = example["label"].lower()
        if any(kw in label for kw in text_keywords):
            has_text.append(i)
        else:
            no_text.append(i)

    random.seed(RANDOM_SEED)
    n_text = min(700, len(has_text))
    n_no_text = min(300, len(no_text))
    selected = (
        random.sample(has_text, n_text) +
        random.sample(no_text, n_no_text)
    )
    random.shuffle(selected)
    sampled = dataset.select(selected[:SAMPLE_SIZE])

    to_process = [
        {"idx": i, "description": example["label"]}
        for i, example in enumerate(sampled)
    ]

    batches = [
        to_process[i:i + BATCH_SIZE]
        for i in range(0, len(to_process), BATCH_SIZE)
    ]

    qa_map = {}

    for batch_num, batch in enumerate(tqdm(batches, desc="Generating")):
        try:
            results = generate_qa_from_descriptions(batch)
            for item in results:
                qa_map[item["idx"]] = {
                    "question": item["question"],
                    "answer": item["answer"],
                }
        except Exception as e:
            print(f"\nError in batch {batch_num}: {e}")

        time.sleep(0.5)

    results = []
    skipped = 0

    for i, example in enumerate(tqdm(sampled, desc="Building")):
        if i not in qa_map:
            skipped += 1
            continue

        qa = qa_map[i]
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
            question=qa["question"],
            answer=qa["answer"],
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
