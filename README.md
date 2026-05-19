# Russian-Language Multimodal VLM Benchmark

A benchmark for evaluating Vision-Language Models (VLMs) on Russian-language inputs across five task categories: general visual QA, Cyrillic text in images, spatial reasoning, hallucination robustness, and document understanding.

The evaluation is generation-based: models produce free-text answers in Russian, scored by Exact Match or an LLM judge (JudgeScore). All datasets follow a unified MERA-inspired schema.

## Motivation

English-language VLM benchmarks (MMBench, VQAv2, MMEB) are well established. Russian NLP benchmarks like MERA and LIBRA cover only text. Machine-translated versions of MMBench on HuggingFace lack standardized metrics and baseline results. This project provides five Russian-language multimodal datasets, a reproducible evaluation pipeline, and a full evaluation matrix of five production VLMs across all five datasets.

## Datasets

| Dataset | Source | Task type | Primary metric | Size |
|---|---|---|---|---:|
| `dataset_okvqa_ru` | OK-VQA (translated via Claude) | Open-domain VQA | JudgeScore | 1 000 |
| `dataset_memes_ru` | yaneivan/memes_caption | Cyrillic OCR + QA | JudgeScore | 820 |
| `dataset_spatial_ru` | Visual Spatial Reasoning | Spatial relations | Exact Match | 1 000 |
| `dataset_hallucination_ru` | Derived from OK-VQA images | Object hallucination | Adapted EM | 1 000 |
| `dataset_document_ru` | Russian financial/regulatory PDFs (original) | Document QA | JudgeScore | 254 |

Each example follows a uniform schema:

```json
{
  "instruction": "Внимательно посмотри на изображение <image> и ответь на вопрос.\nВопрос: {question}",
  "inputs": { "image": "images/00042.jpg", "question": "Какого цвета кошка?" },
  "outputs": ["рыжая", "оранжевая", "рыжий"],
  "meta": { "id": 42, "source": "OK-VQA", "original_question": "What color is the cat?" }
}
```

The Document dataset adds metadata fields used for slice analysis: `document_type`, `difficulty`, `element_type`, `page_number`, `original_pdf`, `split`.

### Images

Dataset images are excluded from git for size reasons (~600 MB total). To regenerate them, run the corresponding `build_*_dataset.py` script. To use the existing JSONL files without rebuilding, you can host the images separately (Hugging Face Datasets recommended) or request a release archive.

## Metrics

| Metric | When | What it does |
|---|---|---|
| Exact Match | Spatial Reasoning | Lowercase, strip punctuation, equality against any reference |
| Adapted Exact Match | Hallucination | Returns 1.0 if prediction and reference both contain «нет» |
| JudgeScore | OK-VQA, Memes, Document | `claude-sonnet-4-5` returns 0.0 / 1.0 based on semantic equivalence |

## Repository layout

```
rumm-bench/
├── eval/
│   ├── metrics.py              exact_match, judge_score
│   ├── inference_app.py        Gradio interactive evaluator
│   ├── run_eval.py             headless batch evaluator (CLI)
│   ├── aggregate_results.py    per-model leaderboard + slice breakdowns
│   └── correlate_with_mera.py  compare scores against MERA leaderboard
├── builders/
│   ├── translate_okvqa.py      OK-VQA translation pipeline
│   └── build_*_dataset.py      dataset construction (one per dataset)
├── qc/
│   └── check_quality*.py       per-dataset manual QC helpers
├── notebooks/
│   └── Gradio.ipynb            Colab notebook for self-hosting open-weight VLMs
├── telegram_bot.py             human-baseline annotation bot (SQLite)
├── run_all.sh                  reproduce the full 5x5 evaluation matrix
├── requirements.txt
├── dataset_*_ru/
│   ├── data.jsonl
│   └── images/                 (gitignored; regenerate with build scripts)
└── results/                    per-model per-dataset JSONL outputs
```

All scripts assume they're invoked from the repo root so the `dataset_*_ru/` and `results/` paths resolve correctly.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Set API keys:

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # required for dataset construction and the judge
export OPENROUTER_API_KEY=sk-or-...      # required for batch evaluation
export TELEGRAM_BOT_TOKEN=...            # only for the annotation bot
```

For Document dataset construction also install `poppler`:

```bash
brew install poppler             # macOS
apt-get install poppler-utils    # Linux
```

## Building the datasets

| Dataset | Command |
|---|---|
| OK-VQA | `python builders/translate_okvqa.py` |
| Memes | `python builders/build_memes_dataset.py` |
| Spatial | `python builders/build_spatial_dataset.py` |
| Hallucination | `python builders/build_hallucination_dataset.py` |
| Document | `python builders/build_document_dataset.py --target 250` |

The Document builder accepts `--local-pdfs DIR` to use locally collected PDFs in addition to the hard-coded URL list.

## Running an evaluation

### Interactive (single model, exploratory)

```bash
python eval/inference_app.py
```

Opens a Gradio UI. Pick a base URL (OpenRouter or any OpenAI-compatible endpoint), API key, model ID, dataset, and sample size.

### Headless batch (full reproducible matrix)

Single model on one dataset:

```bash
python eval/run_eval.py \
    --dataset Document \
    --model openai/gpt-5.4-mini \
    --output results/gpt-5.4-mini__Document.jsonl
```

Resumable: rerunning the same command skips example IDs already in the output file.

Full 5x5 matrix (the reproduction script):

```bash
./run_all.sh
```

Aggregate any collection of result files into a leaderboard with confidence intervals and slice breakdowns:

```bash
python eval/aggregate_results.py results/*.jsonl --csv leaderboard.csv
```

## Results

Full evaluation on all five datasets at full sample size, five models accessed via OpenRouter. Approximately 20 000 model calls and 12 000 judge calls, total cost approximately $25.

| Model | OK-VQA | Memes | Spatial | Hallucination | Document | Avg |
|---|---:|---:|---:|---:|---:|---:|
| `qwen/qwen3-vl-235b-a22b-instruct` | 0.719 | 0.893 | 0.368 | 0.938 | 0.730 | **0.722** |
| `google/gemini-3.1-flash-lite`     | 0.671 | 0.938 | 0.269 | 0.899 | 0.853 | 0.691 |
| `openai/gpt-5.4-mini`              | 0.664 | 0.888 | 0.322 | 0.854 | 0.877 | 0.683 |
| `google/gemma-4-31b-it`            | 0.666 | 0.938 | 0.230 | 0.919 | 0.485 | 0.666 |
| `anthropic/claude-haiku-4.5`       | 0.681 | 0.824 | 0.239 | 0.909 | 0.627 | 0.654 |

95% Wilson confidence intervals on the overall averages are approximately ±0.014.

Key observations:

- No single model dominates all five tasks. The per-dataset winner is different on three of the five tasks.
- Document Understanding shows a 39-point spread between the best (GPT-5.4 Mini at 0.877) and worst (Gemma 4 at 0.485) models, the widest of any task. Within-vendor open-vs-closed comparison (Gemini Flash Lite vs Gemma 4) shows a 37-point gap on this task while the two models tie on Memes.
- Spatial scores are uniformly low (0.23–0.37) under Exact Match; this is partly a metric artefact from Russian synonym pairs.
- Hallucination Robustness is approaching saturation for current frontier models.

## Human-baseline annotation

A Telegram bot collects human answers to the same questions models are evaluated on:

```bash
python telegram_bot.py
```

Commands: `/next` for a new example, `/skip` to skip, `/stats` for progress. Answers are stored with annotator ID and UTC timestamp in `annotations.db` (gitignored).

## License

Code is released under the MIT license. Datasets inherit their source licenses (OK-VQA: CC BY 4.0; Visual Spatial Reasoning: Apache 2.0; yaneivan/memes_caption: see source; Russian PDFs used in the Document dataset are publicly redistributable government and corporate publications). Check each source before redistributing.
