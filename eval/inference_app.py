import base64
import json
import os
import random
import threading
import time
from pathlib import Path

import anthropic
import gradio as gr
from openai import OpenAI

from metrics import exact_match, judge_score

REQUEST_DELAY = 3.0

DATASETS = {
    "OK-VQA":       {"path": Path("dataset_okvqa_ru"),       "metric": "judge"},
    "Memes":        {"path": Path("dataset_memes_ru"),        "metric": "judge"},
    "Spatial":      {"path": Path("dataset_spatial_ru"),      "metric": "em"},
    "Hallucination":{"path": Path("dataset_hallucination_ru"),"metric": "em"},
    "Document":     {"path": Path("dataset_document_ru"),     "metric": "judge", "split": "test"},
}


def load_examples(
    dataset_name: str,
    sample_size: int,
    seed: int = 42,
    split: str | None = None,
) -> list[dict]:
    cfg = DATASETS[dataset_name]
    jsonl = cfg["path"] / "data.jsonl"
    examples = [
        json.loads(line)
        for line in jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    effective_split = split if split is not None else cfg.get("split")
    if effective_split is not None:
        examples = [ex for ex in examples if ex["meta"].get("split") == effective_split]
    random.seed(seed)
    return random.sample(examples, min(sample_size, len(examples)))


def encode_image(image_path: Path) -> str:
    return base64.standard_b64encode(image_path.read_bytes()).decode("utf-8")


def call_model(client: OpenAI, model: str, instruction: str, question: str, image_path: Path) -> str:
    prompt = instruction.replace("{question}", question).replace("<image>", "")
    image_data = encode_image(image_path)
    uses_new_tokens_param = any(model.startswith(p) for p in ("gpt-5", "o1", "o3", "o4"))
    tokens_kwarg = {"max_completion_tokens": 256} if uses_new_tokens_param else {"max_tokens": 256}
    response = client.chat.completions.create(
        model=model,
        **tokens_kwarg,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                },
                {"type": "text", "text": prompt},
            ],
        }],
    )
    return response.choices[0].message.content.strip()


def run_evaluation(
    base_url: str,
    api_key: str,
    model: str,
    dataset_name: str,
    sample_size: int,
    progress_cb,
    log_cb,
    result_cb,
):
    oai_client = OpenAI(base_url=base_url.rstrip("/"), api_key=api_key)
    anthropic_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
    metric_type = DATASETS[dataset_name]["metric"]
    dataset_path = DATASETS[dataset_name]["path"]

    try:
        examples = load_examples(dataset_name, sample_size)
    except Exception as e:
        log_cb(f"ERROR loading dataset: {e}\n")
        return

    log_cb(f"{len(examples)} examples, model={model}\n\n")

    rows = []
    scores = []
    start = time.time()

    for i, ex in enumerate(examples):
        instruction = ex["instruction"]
        question = ex["inputs"]["question"]
        image_rel = ex["inputs"]["image"]
        image_path = dataset_path / image_rel
        references = ex["outputs"]

        if not image_path.exists():
            log_cb(f"[{i+1}/{len(examples)}] SKIP — image not found: {image_path}\n")
            progress_cb((i + 1) / len(examples))
            continue

        try:
            prediction = call_model(oai_client, model, instruction, question, image_path)
        except Exception as e:
            log_cb(f"[{i+1}/{len(examples)}] ERROR: {e}\n")
            progress_cb((i + 1) / len(examples))
            continue

        if metric_type == "em":
            score = exact_match(prediction, references)
        else:
            score = judge_score(question, prediction, references, anthropic_client)

        scores.append(score)
        rows.append([
            question,
            prediction,
            " | ".join(references[:3]),
            f"{score:.1f}",
        ])

        elapsed = time.time() - start
        avg = sum(scores) / len(scores)
        log_cb(
            f"[{i+1}/{len(examples)}] score={score:.1f}  avg={avg:.3f}  "
            f"elapsed={elapsed:.0f}s\n"
            f"  Q: {question[:60]}\n"
            f"  A: {prediction[:80]}\n\n"
        )
        progress_cb((i + 1) / len(examples))
        result_cb(rows[:], scores[:], time.time() - start)
        delay = 15.0 if ":free" in model else REQUEST_DELAY
        time.sleep(delay)

    elapsed = time.time() - start
    avg = sum(scores) / len(scores) if scores else 0.0
    log_cb(f"\nDone. avg={avg:.3f}  n={len(scores)}  elapsed={elapsed:.0f}s\n")
    result_cb(rows, scores, elapsed)


def build_app():
    with gr.Blocks(title="VLM Benchmark Evaluator") as app:
        gr.Markdown("## VLM Benchmark Evaluator")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Settings")
                base_url_in = gr.Textbox(
                    label="Base URL",
                    value="https://openrouter.ai/api/v1",
                )
                api_key_in = gr.Textbox(label="API Key", type="password")
                model_in = gr.Textbox(
                    label="Model",
                    value="qwen/qwen2.5-vl-72b-instruct",
                    placeholder="e.g. qwen/qwen2.5-vl-72b-instruct",
                )
                dataset_in = gr.Dropdown(
                    label="Dataset",
                    choices=list(DATASETS.keys()),
                    value="OK-VQA",
                )
                sample_in = gr.Number(label="Sample size", value=50, minimum=1, maximum=1000, precision=0)
                run_btn = gr.Button("Run Evaluation", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("### Results")
                progress_bar = gr.Slider(
                    label="Progress",
                    minimum=0, maximum=1, value=0, interactive=False,
                )
                log_box = gr.Textbox(
                    label="Log",
                    lines=12,
                    max_lines=12,
                    interactive=False,
                )
                results_table = gr.Dataframe(
                    headers=["Question", "Model answer", "Reference", "Score"],
                    datatype=["str", "str", "str", "str"],
                    label="Per-example results",
                    wrap=True,
                )
                with gr.Row():
                    avg_score_out = gr.Number(label="Avg score", interactive=False)
                    total_out = gr.Number(label="Total examples", interactive=False)
                    elapsed_out = gr.Number(label="Time elapsed (s)", interactive=False)

        state_log = gr.State("")
        state_rows = gr.State([])
        state_scores = gr.State([])
        state_elapsed = gr.State(0.0)
        state_progress = gr.State(0.0)
        state_running = gr.State(False)

        _log_buf = [""]
        _rows_buf = [[]]
        _scores_buf = [[]]
        _elapsed_buf = [0.0]
        _progress_buf = [0.0]
        _running = [False]

        def on_run(base_url, api_key, model, dataset_name, sample_size):
            if _running[0]:
                return
            _log_buf[0] = ""
            _rows_buf[0] = []
            _scores_buf[0] = []
            _elapsed_buf[0] = 0.0
            _progress_buf[0] = 0.0
            _running[0] = True

            def log_cb(msg):
                _log_buf[0] += msg

            def progress_cb(val):
                _progress_buf[0] = val

            def result_cb(rows, scores, elapsed):
                _rows_buf[0] = rows
                _scores_buf[0] = scores
                _elapsed_buf[0] = elapsed

            def worker():
                try:
                    run_evaluation(
                        base_url, api_key, model, dataset_name, int(sample_size),
                        progress_cb, log_cb, result_cb,
                    )
                finally:
                    _running[0] = False

            threading.Thread(target=worker, daemon=True).start()

        def poll():
            scores = _scores_buf[0]
            avg = sum(scores) / len(scores) if scores else 0.0
            return (
                _progress_buf[0],
                _log_buf[0],
                _rows_buf[0],
                avg,
                len(scores),
                round(_elapsed_buf[0], 1),
            )

        run_btn.click(
            fn=on_run,
            inputs=[base_url_in, api_key_in, model_in, dataset_in, sample_in],
            outputs=[],
        )

        timer = gr.Timer(value=1)
        timer.tick(
            fn=poll,
            inputs=[],
            outputs=[progress_bar, log_box, results_table, avg_score_out, total_out, elapsed_out],
        )

    return app


if __name__ == "__main__":
    build_app().launch()
