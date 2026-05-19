"""Build a Russian-language document understanding dataset in MERA format.

Requires: pdf2image, anthropic, requests, tqdm, pdfplumber, poppler.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Optional

import anthropic
import requests
import urllib3
from tqdm import tqdm

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    from pdf2image import convert_from_path, pdfinfo_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False
    convert_from_path = None
    pdfinfo_from_path = None

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

RANDOM_SEED = 42
REQUEST_DELAY = 0.5
PAGES_PER_PDF = 2
DIFFICULTY_MIN = 2
DPI = 150
JPEG_QUALITY = 85
CLAUDE_MODEL = "claude-sonnet-4-6"
DOWNLOAD_TIMEOUT = 90

OUTPUT_DIR = Path("dataset_document_ru")
PDF_CACHE_DIR = Path("pdf_cache")

random.seed(RANDOM_SEED)

CLAUDE_PROMPT = """\
Ты видишь страницу русскоязычного документа.

Найди на странице таблицу, список или структурированный раздел.
Придумай один конкретный вопрос, ответ на который:
- Требует внимательного чтения документа
- Не очевиден без изображения
- Имеет однозначный краткий ответ (число, название, дата, короткая фраза)

Оцени сложность вопроса: 1 (простой), 2 (средний), 3 (сложный).

Верни только JSON без пояснений:
{
  "question": "...",
  "answer": "...",
  "difficulty": 2,
  "element_type": "table"
}
"""

INSTRUCTION_TEMPLATE = (
    "Внимательно изучи изображение документа <image> и ответь на вопрос.\n"
    "Отвечай точно и кратко.\n"
    "Вопрос: {question}"
)

PDF_SOURCES = [
    {
        "url": "http://www.cbr.ru/Collection/Collection/File/49041/ar_2023.pdf",
        "filename": "cbr_ar_2023.pdf",
        "type": "financial_report",
    },
    {
        "url": "http://www.cbr.ru/collection/collection/file/44007/4q_2022_1q_2023.pdf",
        "filename": "cbr_fsr_2022q4_2023q1.pdf",
        "type": "financial_report",
    },
    {
        "url": "https://www.cbr.ru/collection/collection/file/59419/2q_3q_2025.pdf",
        "filename": "cbr_fsr_2025q2q3.pdf",
        "type": "financial_report",
    },
    {
        "url": "http://www.cbr.ru/collection/collection/file/33327/ofs_21-1.pdf",
        "filename": "cbr_fsr_2020q4_2021q1.pdf",
        "type": "financial_report",
    },
    {
        "url": "https://minfin.gov.ru/common/upload/library/2024/06/main/Kniga_2023.pdf",
        "filename": "minfin_budget_2023.pdf",
        "type": "financial_report",
    },
    {
        "url": "https://minfin.gov.ru/common/upload/library/2023/02/main/BDG.pdf",
        "filename": "minfin_bdg.pdf",
        "type": "financial_report",
    },
    {
        "url": "https://minfin.gov.ru/common/upload/library/2023/08/main/Illustrirovannoe_izdanie_za_2022_god.pdf",
        "filename": "minfin_budget_illustrated_2022.pdf",
        "type": "financial_report",
    },
    {
        "url": "https://minfin.gov.ru/common/upload/library/2023/10/main/0749_Budget_2024-2026_corr.pdf",
        "filename": "minfin_budget_citizens_2024_2026.pdf",
        "type": "regulatory",
    },
    {
        "url": "https://minfin.gov.ru/common/upload/library/2022/11/main/BG_2023.pdf",
        "filename": "minfin_budget_citizens_2023_2025.pdf",
        "type": "regulatory",
    },
    {
        "url": "https://rosstat.gov.ru/storage/mediabank/Ejegodnik_2023.pdf",
        "filename": "rosstat_yearbook_2023.pdf",
        "type": "regulatory",
    },
    {
        "url": "https://rosstat.gov.ru/storage/mediabank/Prom_proiz-vo_2023.pdf",
        "filename": "rosstat_industry_2023.pdf",
        "type": "regulatory",
    },
    {
        "url": "http://ssl.rosstat.gov.ru/storage/mediabank/Trud_2023.pdf",
        "filename": "rosstat_labour_2023.pdf",
        "type": "regulatory",
    },
    {
        "url": "http://ssl.rosstat.gov.ru/storage/mediabank/Zdravoohran-2023.pdf",
        "filename": "rosstat_healthcare_2023.pdf",
        "type": "regulatory",
    },
    {
        "url": "https://www.rosneft.ru/upload/site1/document_file/a_report_2023.pdf",
        "filename": "rosneft_ar_2023_rus.pdf",
        "type": "financial_report",
    },
    {
        "url": "https://www.rosneft.ru/upload/site1/document_file/a_report_2022.pdf",
        "filename": "rosneft_ar_2022_rus.pdf",
        "type": "financial_report",
    },
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def download_pdf(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        log.info(f"  [cache]  {dest.name} ({dest.stat().st_size // 1024} KB)")
        return True

    log.info(f"  [dl]     {url}")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; AcademicResearchBot/1.0; "
            "+https://example.com/bot)"
        )
    }
    # rosstat hosts present a cert chain `requests` rejects; retry without verify.
    for verify in (True, False):
        try:
            resp = requests.get(
                url, headers=headers, timeout=DOWNLOAD_TIMEOUT,
                stream=True, allow_redirects=True, verify=verify,
            )
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "").lower()
            if "html" in content_type:
                log.warning(f"  [skip]   got HTML instead of PDF (login wall?)")
                return False

            data = resp.content
            if len(data) < 10_000:
                log.warning(f"  [skip]   response too small ({len(data)} bytes), likely an error page")
                return False

            dest.write_bytes(data)
            log.info(f"  [ok]     {dest.name} ({len(data) // 1024} KB)")
            return True

        except requests.exceptions.SSLError as exc:
            if verify:
                log.info(f"  [retry]  SSL error, retrying without verification")
                continue
            log.warning(f"  [fail]   {exc}")
            return False
        except requests.exceptions.RequestException as exc:
            log.warning(f"  [fail]   {exc}")
            return False
    return False


def is_valid_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"%PDF"
    except OSError:
        return False


def get_page_count(pdf_path: Path) -> int:
    if PDFPLUMBER_AVAILABLE:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                return len(pdf.pages)
        except Exception:
            pass

    if PDF2IMAGE_AVAILABLE and pdfinfo_from_path is not None:
        try:
            info = pdfinfo_from_path(str(pdf_path))
            return int(info.get("Pages", 10))
        except Exception:
            pass

    return 10


def find_content_pages(pdf_path: Path, max_pages: int | None = None) -> list[int]:
    if max_pages is None:
        max_pages = PAGES_PER_PDF
    if PDFPLUMBER_AVAILABLE:
        result = _find_pages_pdfplumber(pdf_path, max_pages)
        if result:
            return result

    return _find_pages_heuristic(pdf_path, max_pages)


def _find_pages_pdfplumber(pdf_path: Path, max_pages: int) -> list[int]:
    scored: list[tuple[int, int]] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            n = len(pdf.pages)
            start = 1 if n > 2 else 0
            end = n - 1 if n > 2 else n
            candidates = list(range(start, end))
            random.shuffle(candidates)

            for i in candidates[:50]:
                try:
                    page = pdf.pages[i]
                    score = 0

                    tables = page.find_tables()
                    score += len(tables) * 15

                    text = page.extract_text() or ""
                    score += len(re.findall(r"\d{4}", text))
                    score += len(re.findall(r"\d[\d\s]*[,\.]\d+", text))
                    score += text.count("%") * 2
                    for word in ("млн", "млрд", "тыс", "руб", "₽"):
                        score += text.count(word) * 2
                    if len(text.strip()) < 200:
                        score -= 20

                    if score > 0:
                        scored.append((score, i))
                except Exception:
                    continue

    except Exception as exc:
        log.debug(f"pdfplumber failed on {pdf_path.name}: {exc}")
        return []

    scored.sort(key=lambda x: x[0], reverse=True)
    return [idx for _, idx in scored[:max_pages]]


def _find_pages_heuristic(pdf_path: Path, max_pages: int) -> list[int]:
    total = get_page_count(pdf_path)
    start = 1
    end = max(2, total - 2)
    upper = min(end, start + max(10, total // 3))
    candidates = list(range(start, upper + 1))
    random.shuffle(candidates)
    return candidates[:max_pages]


def page_to_jpeg(pdf_path: Path, page_idx: int, output_path: Path) -> bool:
    if not PDF2IMAGE_AVAILABLE or convert_from_path is None:
        log.error("pdf2image not installed. Run: pip install pdf2image")
        return False
    try:
        images = convert_from_path(
            str(pdf_path),
            dpi=DPI,
            first_page=page_idx + 1,
            last_page=page_idx + 1,
            fmt="jpeg",
        )
        if not images:
            return False
        images[0].save(output_path, "JPEG", quality=JPEG_QUALITY, optimize=True)
        return True
    except Exception as exc:
        log.warning(f"  [img-fail] page {page_idx + 1}: {exc}")
        return False


def generate_qa(client: anthropic.Anthropic, image_path: Path) -> Optional[dict]:
    try:
        with open(image_path, "rb") as fh:
            b64 = base64.standard_b64encode(fh.read()).decode()
    except OSError as exc:
        log.warning(f"  [read-fail] {exc}")
        return None

    try:
        msg = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": CLAUDE_PROMPT},
                    ],
                }
            ],
        )
        return _parse_claude_response(msg.content[0].text)
    except anthropic.RateLimitError:
        log.warning("  [rate-limit] sleeping 60 s …")
        time.sleep(60)
        return None
    except anthropic.APIError as exc:
        log.warning(f"  [api-fail] {exc}")
        return None


def _parse_claude_response(text: str) -> Optional[dict]:
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        log.debug(f"No JSON in response: {text[:200]!r}")
        return None
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError as exc:
        log.debug(f"JSON parse error: {exc}; raw={text[:200]!r}")
        return None

    required = {"question", "answer", "difficulty", "element_type"}
    if not required.issubset(data):
        log.debug(f"Missing keys {required - set(data)} in: {data}")
        return None

    try:
        data["difficulty"] = int(data["difficulty"])
    except (ValueError, TypeError):
        log.debug(f"Bad difficulty value: {data.get('difficulty')!r}")
        return None

    valid_types = {"table", "list", "text"}
    if data["element_type"] not in valid_types:
        data["element_type"] = "text"

    return data


def build_record(
    example_id: int,
    image_rel: str,
    qa: dict,
    doc_type: str,
    pdf_name: str,
    page_number: int,
) -> dict:
    return {
        "instruction": INSTRUCTION_TEMPLATE,
        "inputs": {
            "image": image_rel,
            "question": qa["question"],
        },
        "outputs": [qa["answer"]],
        "meta": {
            "id": example_id,
            "source": "document_ru",
            "document_type": doc_type,
            "original_pdf": pdf_name,
            "page_number": page_number + 1,
            "difficulty": qa["difficulty"],
            "element_type": qa["element_type"],
        },
    }


def process_pdf(
    pdf_path: Path,
    doc_type: str,
    client: anthropic.Anthropic,
    image_dir: Path,
    next_id: int,
    seen_pages: set[tuple[str, int]] | None = None,
) -> list[dict]:
    records: list[dict] = []
    seen_pages = seen_pages or set()

    log.info(f"Processing {pdf_path.name} …")
    page_indices = find_content_pages(pdf_path)
    if not page_indices:
        log.warning(f"  No candidate pages found")
        return records

    before = len(page_indices)
    page_indices = [p for p in page_indices if (pdf_path.name, p + 1) not in seen_pages]
    skipped = before - len(page_indices)
    if skipped:
        log.info(f"  Skipping {skipped} page(s) already in dataset")
    if not page_indices:
        return records

    log.info(f"  Selected pages (0-based): {page_indices}")

    for page_idx in page_indices:
        img_name = f"{next_id + len(records):05d}.jpg"
        img_path = image_dir / img_name
        img_rel = f"images/{img_name}"

        log.info(f"  page {page_idx + 1:>3} -> {img_name}")

        if not page_to_jpeg(pdf_path, page_idx, img_path):
            continue

        time.sleep(REQUEST_DELAY)
        qa = generate_qa(client, img_path)

        if qa is None:
            log.info("  [skip] QA generation returned nothing")
            img_path.unlink(missing_ok=True)
            continue

        if qa["difficulty"] < DIFFICULTY_MIN:
            log.info(f"  [skip] difficulty={qa['difficulty']} < {DIFFICULTY_MIN}")
            img_path.unlink(missing_ok=True)
            continue

        record = build_record(
            example_id=next_id + len(records),
            image_rel=img_rel,
            qa=qa,
            doc_type=doc_type,
            pdf_name=pdf_path.name,
            page_number=page_idx,
        )
        records.append(record)
        log.info(
            f"  id={record['meta']['id']}  diff={qa['difficulty']}  "
            f"type={qa['element_type']}  q={qa['question'][:70]!r}"
        )

    return records


def load_local_pdfs(local_dir: Path) -> list[dict]:
    financial_kw = (
        "budget", "бюджет", "fin", "bank", "банк", "сбер",
        "баланс", "отчет", "отчёт", "примечан", "форма",
        "прибыл", "убытк", "капитал", "денежн", "роснефт", "газпром",
    )
    regulatory_kw = (
        "law", "закон", "reg", "норм", "аудит", "заключение", "указ", "постанов",
    )
    scientific_kw = (
        "матема", "matem", "модел", "modelir", "исследован", "issledov",
        "научн", "nauchn", "журнал", "zhurnal", "статья", "statya",
        "теори", "teor", "метод", "metod",
    )

    sources = []
    for pdf_path in sorted(local_dir.glob("*.pdf")):
        name_lower = pdf_path.name.lower()
        if any(k in name_lower for k in regulatory_kw):
            doc_type = "regulatory"
        elif any(k in name_lower for k in scientific_kw):
            doc_type = "scientific"
        elif any(k in name_lower for k in financial_kw):
            doc_type = "financial_report"
        else:
            doc_type = "financial_report"

        sources.append({
            "url": None,
            "filename": pdf_path.name,
            "type": doc_type,
            "_local_path": pdf_path,
        })
    log.info(f"Loaded {len(sources)} local PDFs from {local_dir}")
    return sources


def print_stats(records: list[dict]) -> None:
    if not records:
        return
    type_counts: dict[str, int] = {}
    diff_counts: dict[int, int] = {}
    elem_counts: dict[str, int] = {}
    for r in records:
        m = r["meta"]
        type_counts[m["document_type"]] = type_counts.get(m["document_type"], 0) + 1
        diff_counts[m["difficulty"]] = diff_counts.get(m["difficulty"], 0) + 1
        elem_counts[m["element_type"]] = elem_counts.get(m["element_type"], 0) + 1

    log.info(f"Total examples : {len(records)}")
    log.info(f"Document types : {dict(sorted(type_counts.items()))}")
    log.info(f"Difficulty     : {dict(sorted(diff_counts.items()))}")
    log.info(f"Element types  : {dict(sorted(elem_counts.items()))}")


def main() -> None:
    global DPI, PAGES_PER_PDF
    parser = argparse.ArgumentParser(
        description="Build a Russian document QA dataset in MERA format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--local-pdfs",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory of local PDFs to use (in addition to downloaded ones)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Where to write data.jsonl and images/",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=300,
        help="Stop after this many examples",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DPI,
        help="Image resolution in DPI",
    )
    parser.add_argument(
        "--pages-per-pdf",
        type=int,
        default=PAGES_PER_PDF,
        help="Number of pages to sample from each PDF",
    )
    args = parser.parse_args()

    if not PDF2IMAGE_AVAILABLE:
        log.error(
            "pdf2image is required.\n"
            "  pip install pdf2image\n"
            "  brew install poppler   # macOS\n"
            "  apt-get install poppler-utils  # Linux"
        )
        return

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        log.error("ANTHROPIC_API_KEY environment variable is not set.")
        return

    output_dir: Path = args.output_dir
    image_dir = output_dir / "images"
    data_file = output_dir / "data.jsonl"
    PDF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    client = anthropic.Anthropic(api_key=api_key)
    DPI = args.dpi
    PAGES_PER_PDF = args.pages_per_pdf

    sources: list[dict] = list(PDF_SOURCES)
    if args.local_pdfs and args.local_pdfs.is_dir():
        sources.extend(load_local_pdfs(args.local_pdfs))
    elif args.local_pdfs:
        log.warning(f"--local-pdfs path not found: {args.local_pdfs}")

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(sources)

    existing: list[dict] = []
    if data_file.exists():
        with open(data_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        existing.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        if existing:
            log.info(f"Resuming: {len(existing)} examples already in {data_file}")

    seen_pages: set[tuple[str, int]] = {
        (r["meta"]["original_pdf"], r["meta"]["page_number"]) for r in existing
    }
    next_id = len(existing)

    all_records = list(existing)

    with open(data_file, "a", encoding="utf-8") as out_f:
        pdf_bar = tqdm(sources, desc="PDFs", unit="pdf")
        for source in pdf_bar:
            if next_id >= args.target:
                log.info(f"Reached target of {args.target} examples, stopping.")
                break

            filename = source["filename"]
            doc_type = source["type"]

            local_path: Optional[Path] = source.get("_local_path")
            if local_path is not None:
                pdf_path = local_path
            else:
                pdf_path = PDF_CACHE_DIR / filename
                url = source["url"]
                if not url:
                    continue
                if not download_pdf(url, pdf_path):
                    continue

            if not is_valid_pdf(pdf_path):
                log.warning(f"  [skip] {filename} is not a valid PDF")
                if pdf_path.exists() and not source.get("_local_path"):
                    pdf_path.unlink(missing_ok=True)
                continue

            try:
                new_records = process_pdf(
                    pdf_path, doc_type, client, image_dir, next_id, seen_pages
                )
            except Exception as exc:
                log.warning(f"  [error] {filename}: {exc}", exc_info=True)
                continue

            for rec in new_records:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                all_records.append(rec)
                seen_pages.add((rec["meta"]["original_pdf"], rec["meta"]["page_number"]))

            next_id += len(new_records)
            pdf_bar.set_postfix({"examples": next_id})

    log.info(f"Data file        : {data_file}")
    log.info(f"Images directory : {image_dir}")
    print_stats(all_records)

    if next_id < 200:
        log.warning(
            f"Only {next_id} examples collected (target >= 200). "
            "Many download URLs may have changed. Try --local-pdfs DIR with your own PDFs, "
            "or download manually into pdf_cache/."
        )


if __name__ == "__main__":
    main()
