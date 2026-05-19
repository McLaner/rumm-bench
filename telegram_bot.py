import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "annotations.db"
BASE_DIR = Path(__file__).parent

DATASETS = [
    "dataset_okvqa_ru",
    "dataset_memes_ru",
    "dataset_spatial_ru",
    "dataset_hallucination_ru",
]

DATASET_LABELS = {
    "dataset_okvqa_ru": "OK-VQA",
    "dataset_memes_ru": "Мемы",
    "dataset_spatial_ru": "Пространство",
    "dataset_hallucination_ru": "Галлюцинации",
}

pending: dict[int, int] = {}


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS annotations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset     TEXT    NOT NULL,
            image_path  TEXT    NOT NULL,
            question    TEXT    NOT NULL,
            "references" TEXT    NOT NULL,
            human_answer TEXT,
            annotator_id INTEGER,
            timestamp   TEXT
        )
    """)
    conn.commit()
    return conn


def load_datasets(conn: sqlite3.Connection) -> None:
    if conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] > 0:
        return

    for dataset_name in DATASETS:
        jsonl_path = BASE_DIR / dataset_name / "data.jsonl"
        if not jsonl_path.exists():
            logger.warning("Dataset not found: %s", jsonl_path)
            continue

        rows = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                image_path = str(BASE_DIR / dataset_name / item["inputs"]["image"])
                question = item["inputs"]["question"]
                refs = json.dumps(item["outputs"], ensure_ascii=False)
                rows.append((dataset_name, image_path, question, refs))

        conn.executemany(
            'INSERT INTO annotations (dataset, image_path, question, "references") VALUES (?, ?, ?, ?)',
            rows,
        )
        conn.commit()
        logger.info("Loaded %d examples from %s", len(rows), dataset_name)


def pick_unannotated(conn: sqlite3.Connection, exclude_ids: list[int]):
    query = "SELECT id, dataset, image_path, question FROM annotations WHERE human_answer IS NULL"
    params: list = []
    if exclude_ids:
        query += f" AND id NOT IN ({','.join('?' * len(exclude_ids))})"
        params = exclude_ids
    query += " ORDER BY RANDOM() LIMIT 1"
    return conn.execute(query, params).fetchone()


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Добро пожаловать в инструмент аннотации изображений!\n\n"
        "Вам будут показаны изображения с вопросами. "
        "Ваша задача — ответить на вопрос кратко и точно, как вы видите на картинке.\n\n"
        "Команды:\n"
        "  /next — получить следующий пример\n"
        "  /skip — пропустить текущий пример\n"
        "  /stats — посмотреть статистику\n\n"
        "Начните с /next!"
    )


async def cmd_next(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    conn: sqlite3.Connection = context.bot_data["conn"]

    active_ids = list(pending.values())
    row = pick_unannotated(conn, active_ids)

    if row is None:
        await update.message.reply_text(
            "Все примеры уже аннотированы! Спасибо за вашу работу."
        )
        return

    row_id, dataset, image_path, question = row
    pending[user_id] = row_id

    label = DATASET_LABELS.get(dataset, dataset)
    caption = f"[{label}]\n\n{question}"

    with open(image_path, "rb") as img:
        await update.message.reply_photo(photo=img, caption=caption)

    await update.message.reply_text("Введите ваш ответ на вопрос:")


async def cmd_skip(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    if user_id in pending:
        del pending[user_id]
        await update.message.reply_text(
            "Пример пропущен. Используйте /next для следующего."
        )
    else:
        await update.message.reply_text(
            "Нет активного примера. Используйте /next чтобы начать."
        )


async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    conn: sqlite3.Connection = context.bot_data["conn"]

    total = conn.execute(
        "SELECT COUNT(*) FROM annotations WHERE human_answer IS NOT NULL"
    ).fetchone()[0]

    per_dataset = conn.execute(
        "SELECT dataset, COUNT(*) FROM annotations"
        " WHERE human_answer IS NOT NULL GROUP BY dataset ORDER BY dataset"
    ).fetchall()

    lines = [f"Всего аннотировано: {total}\n\nПо датасетам:"]
    for dataset, count in per_dataset:
        label = DATASET_LABELS.get(dataset, dataset)
        lines.append(f"  {label}: {count}")

    await update.message.reply_text("\n".join(lines))


async def handle_answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    if user_id not in pending:
        await update.message.reply_text(
            "Используйте /next чтобы получить пример для аннотации."
        )
        return

    conn: sqlite3.Connection = context.bot_data["conn"]
    row_id = pending.pop(user_id)
    answer = update.message.text.strip()
    timestamp = datetime.now(timezone.utc).isoformat()

    conn.execute(
        "UPDATE annotations SET human_answer = ?, annotator_id = ?, timestamp = ? WHERE id = ?",
        (answer, user_id, timestamp, row_id),
    )
    conn.commit()

    await update.message.reply_text(
        "Ответ сохранён! Используйте /next для следующего примера."
    )


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set")

    conn = init_db()
    load_datasets(conn)

    app = Application.builder().token(token).build()
    app.bot_data["conn"] = conn

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("next", cmd_next))
    app.add_handler(CommandHandler("skip", cmd_skip))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_answer))

    logger.info("Bot started")
    app.run_polling()


if __name__ == "__main__":
    main()
