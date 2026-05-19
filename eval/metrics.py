import re
import anthropic


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction: str, references: list[str]) -> float:
    pred = _normalize(prediction)
    if any(pred == _normalize(ref) for ref in references):
        return 1.0
    if "нет" in pred and any("нет" in _normalize(ref) for ref in references):
        return 1.0
    return 0.0


def judge_score(
    question: str,
    prediction: str,
    references: list[str],
    client: anthropic.Anthropic,
) -> float:
    refs_str = "\n".join(f"- {r}" for r in references)
    prompt = f"""Ты оцениваешь качество ответа модели на вопрос по изображению.

Вопрос: {question}
Правильные ответы:
{refs_str}
Ответ модели: {prediction}

Засчитай ответ как верный (1.0) если он семантически совпадает с одним из правильных ответов,
даже если формулировка немного отличается.
Засчитай как неверный (0.0) если смысл существенно расходится.

Верни только одно число: 0.0 или 1.0"""

    try:
        message = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=16,
            messages=[{"role": "user", "content": prompt}]
        )
        return float(message.content[0].text.strip())
    except Exception:
        return 0.0
