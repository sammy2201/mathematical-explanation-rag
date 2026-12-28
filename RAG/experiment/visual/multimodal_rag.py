import argparse
import base64
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
from openai import APIError, OpenAI
from openai.types.responses import ResponseInputContentParam

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from RAG.experiment import baseline


PROCESSED_DIR = baseline.DATA_DIR / "processed"
PAGES_DIR = PROCESSED_DIR / "pages"
DESCRIPTIONS_FILE = PROCESSED_DIR / "visual_descriptions.jsonl"
DPI = 180
VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", baseline.MODEL)
NO_VISUAL_CONTENT = "NO_VISUAL_CONTENT"
VISUAL_PROMPT = """Describe only visually meaningful mathematical content on
this textbook page for retrieval: diagrams, graphs, equations, geometric
relationships, and labels. Identify visible elements, their spatial relations,
axis scales and labels when legible. Include equations or values only when
clearly readable; say when any information is unclear rather than guessing.
Do not transcribe or summarize ordinary textbook paragraphs or solve exercises.
If there are no diagrams, graphs, distinctive equations, or mathematical
labels to describe, respond with exactly NO_VISUAL_CONTENT."""
TEXT_TOP_K = 3
VISUAL_TOP_K = 2
MAX_IMAGES = 2


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    content_type: str
    page_number: int
    image_path: str
    text: str


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def page_image_path(page_number: int) -> Path:
    return PAGES_DIR / f"page_{page_number:04d}.png"


def relative_path(path: Path) -> str:
    return path.relative_to(baseline.PROJECT_ROOT).as_posix()


def image_data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def response_usage(response: Any) -> dict[str, int | None]:
    usage = response.usage
    return {
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "total_tokens": usage.total_tokens if usage else None,
    }


def response_text(response: Any) -> str:
    if response.status != "completed":
        raise ValueError(f"OpenAI response was not completed: {response.status}")
    text = response.output_text.strip()
    if not text:
        raise ValueError("OpenAI returned an empty response.")
    return text


def api_error_message(error: APIError) -> str:
    status = getattr(error, "status_code", None)
    return f"OpenAI request failed ({type(error).__name__}, HTTP status: {status})."


def load_descriptions(pdf_hash: str, page_count: int) -> dict[int, dict[str, Any]]:
    if not DESCRIPTIONS_FILE.exists():
        return {}
    records: dict[int, dict[str, Any]] = {}
    prompt_hash = hashlib.sha256(VISUAL_PROMPT.encode("utf-8")).hexdigest()
    with DESCRIPTIONS_FILE.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                page = record["page_number"]
                if (
                    not isinstance(page, int)
                    or isinstance(page, bool)
                    or page < 1
                    or page > page_count
                    or page in records
                    or record["pdf_sha256"] != pdf_hash
                    or record["vision_model"] != VISION_MODEL
                    or record["prompt_sha256"] != prompt_hash
                    or record["dpi"] != DPI
                    or record["image_path"] != relative_path(page_image_path(page))
                    or not isinstance(record["description"], str)
                    or not record["description"].strip()
                ):
                    raise ValueError("incompatible or duplicate record")
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid or incompatible description at {DESCRIPTIONS_FILE}:"
                    f"{line_number}. Preserve or move the processed data before "
                    "rebuilding it."
                ) from error
            records[page] = record
    return records


def render_page(document: Any, page_number: int) -> Path:
    path = page_image_path(page_number)
    image = document.load_page(page_number - 1).get_pixmap(dpi=DPI, alpha=False)
    png = image.tobytes("png")
    if path.exists():
        if path.read_bytes() != png:
            raise ValueError(
                f"Existing page image does not match the current PDF: {path}. "
                "Preserve or move the processed data before rebuilding it."
            )
    else:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=PAGES_DIR, prefix=".page-", delete=False
            ) as file:
                temporary = Path(file.name)
                file.write(png)
                file.flush()
                os.fsync(file.fileno())
            os.link(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return path


def save_description(record: dict[str, Any]) -> None:
    previous = DESCRIPTIONS_FILE.read_bytes() if DESCRIPTIONS_FILE.exists() else b""
    if previous and not previous.endswith(b"\n"):
        previous += b"\n"
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=DESCRIPTIONS_FILE.parent, prefix=".descriptions-", delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(previous + line)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, DESCRIPTIONS_FILE)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_pages(
    client: OpenAI, document: Any, pages: int, pdf_hash: str
) -> list[dict[str, Any]]:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    records = load_descriptions(pdf_hash, len(document))
    prompt_hash = hashlib.sha256(VISUAL_PROMPT.encode("utf-8")).hexdigest()

    for page_number in range(1, pages + 1):
        image_path = render_page(document, page_number)
        if page_number in records:
            continue
        print(f"Describing page {page_number}/{pages}...", flush=True)
        started = time.perf_counter()
        response = client.responses.create(
            model=VISION_MODEL,
            instructions=VISUAL_PROMPT,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"Describe PDF page {page_number}."},
                    {
                        "type": "input_image",
                        "image_url": image_data_url(image_path),
                        "detail": "high",
                    },
                ],
            }],
            temperature=0,
            max_output_tokens=1200,
        )
        record = {
            "page_number": page_number,
            "image_path": relative_path(image_path),
            "description": response_text(response),
            "pdf_sha256": pdf_hash,
            "dpi": DPI,
            "vision_model": VISION_MODEL,
            "response_model": response.model,
            "prompt_sha256": prompt_hash,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "latency_seconds": round(time.perf_counter() - started, 3),
            "usage": response_usage(response),
        }
        save_description(record)
        records[page_number] = record
    return [records[page] for page in range(1, pages + 1)]


def build_chunks(
    pages: int, descriptions: list[dict[str, Any]]
) -> list[Chunk]:
    text_chunks = baseline.extract_textbook_chunks(max_pages=pages)
    chunks = [
        Chunk(
            chunk.chunk_id,
            "text",
            chunk.page_number,
            relative_path(page_image_path(chunk.page_number)),
            chunk.text,
        )
        for chunk in text_chunks
    ]
    chunks.extend(
        Chunk(
            f"visual-p{record['page_number']:04d}",
            "visual_description",
            record["page_number"],
            record["image_path"],
            record["description"],
        )
        for record in descriptions
        if record["description"].strip() != NO_VISUAL_CONTENT
    )
    return chunks


def retrieve(
    query: list[float],
    chunks: list[Chunk],
    embeddings: list[list[float]],
    text_top_k: int = TEXT_TOP_K,
    visual_top_k: int = VISUAL_TOP_K,
) -> list[tuple[Chunk, float]]:
    if len(chunks) != len(embeddings) or not chunks:
        raise ValueError("Chunk and embedding counts must match and be nonzero.")
    if not query or any(len(vector) != len(query) for vector in embeddings):
        raise ValueError("Embedding dimensions do not match.")
    if text_top_k < 1 or visual_top_k < 1:
        raise ValueError("Retrieval limits must be positive.")
    ranked: dict[str, list[tuple[Chunk, float]]] = {
        "text": [],
        "visual_description": [],
    }
    for chunk, vector in zip(chunks, embeddings):
        if chunk.content_type not in ranked:
            raise ValueError(f"Unknown chunk content type: {chunk.content_type}")
        ranked[chunk.content_type].append(
            (chunk, baseline.cosine_similarity(query, vector))
        )
    return (
        sorted(ranked["text"], key=lambda item: item[1], reverse=True)[:text_top_k]
        + sorted(
            ranked["visual_description"], key=lambda item: item[1], reverse=True
        )[:visual_top_k]
    )


def answer_question(
    client: OpenAI,
    question: dict[str, str],
    chunks: list[Chunk],
    embeddings: list[list[float]],
    text_top_k: int = TEXT_TOP_K,
    visual_top_k: int = VISUAL_TOP_K,
    max_images: int = MAX_IMAGES,
) -> dict[str, Any]:
    if max_images < 1:
        raise ValueError("Image limit must be positive.")
    started = time.perf_counter()
    query_vectors, embedding_tokens = baseline.embed_texts(client, [question["question"]])
    retrieved = retrieve(query_vectors[0], chunks, embeddings, text_top_k, visual_top_k)
    context = "\n\n".join(
        f"[Page {chunk.page_number}; {chunk.content_type}]\n{chunk.text}"
        for chunk, _ in retrieved
    )
    content: list[ResponseInputContentParam] = [{
        "type": "input_text",
        "text": f"{question['question']}\n\nRetrieved textbook excerpts:\n{context}",
    }]
    seen_pages: set[int] = set()
    sent_images: list[dict[str, Any]] = []
    for chunk, _ in retrieved:
        if (
            chunk.content_type == "visual_description"
            and chunk.page_number not in seen_pages
            and len(sent_images) < max_images
        ):
            content.append({
                "type": "input_text",
                "text": f"Original PDF page {chunk.page_number}:",
            })
            content.append({
                "type": "input_image",
                "image_url": image_data_url(baseline.PROJECT_ROOT / chunk.image_path),
                "detail": "high",
            })
            seen_pages.add(chunk.page_number)
            sent_images.append({
                "page_number": chunk.page_number,
                "image_path": chunk.image_path,
            })

    response = client.responses.create(
        model=baseline.MODEL,
        instructions=baseline.SYSTEM_PROMPT,
        input=[{"role": "user", "content": content}],
        temperature=0,
        max_output_tokens=1200,
    )
    return {
        "answer": response_text(response),
        "response_model": response.model,
        "latency_seconds": round(time.perf_counter() - started, 3),
        "usage": {
            **response_usage(response),
            "embedding_tokens": embedding_tokens,
        },
        "retrieved_chunks": [
            {**asdict(chunk), "score": score} for chunk, score in retrieved
        ],
        "sent_images": sent_images,
    }


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multimodal RAG experiment.")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--max-pages", type=positive_int, help="Process the first N pages.")
    scope.add_argument("--full", action="store_true", help="Process the entire textbook.")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Render and describe pages only."
    )
    parser.add_argument(
        "--text-top-k", type=positive_int, default=TEXT_TOP_K,
        help="Maximum retrieved text chunks (default: 3).",
    )
    parser.add_argument(
        "--visual-top-k", type=positive_int, default=VISUAL_TOP_K,
        help="Maximum retrieved visual descriptions (default: 2).",
    )
    parser.add_argument(
        "--max-images", type=positive_int, default=MAX_IMAGES,
        help="Maximum distinct visual pages sent per question (default: 2).",
    )
    args = parser.parse_args()

    if not baseline.API_KEY:
        raise ValueError("OPENAI_API_KEY is missing from the root .env file.")
    if not baseline.TEXTBOOK_FILE.is_file():
        raise FileNotFoundError(f"Textbook PDF not found: {baseline.TEXTBOOK_FILE}")

    output_file = baseline.RESULTS_DIR / (
        f"multimodal_test_{args.max_pages}_answers.jsonl"
        if args.max_pages
        else "multimodal_answers.jsonl"
    )
    if not args.prepare_only and output_file.exists():
        raise FileExistsError(f"{output_file} already exists. Move or rename it first.")

    pdf_hash = file_hash(baseline.TEXTBOOK_FILE)
    client = OpenAI(api_key=baseline.API_KEY)
    with pymupdf.open(str(baseline.TEXTBOOK_FILE)) as document:
        page_count = len(document)
        pages = args.max_pages if args.max_pages else page_count
        if pages > page_count:
            raise ValueError(f"Requested {pages} pages, but the PDF has {page_count}.")
        descriptions = prepare_pages(client, document, pages, pdf_hash)

    if args.prepare_only:
        print(f"Prepared {pages} pages in {PROCESSED_DIR}.")
        return

    questions = baseline.load_questions()
    chunks = build_chunks(pages, descriptions)
    print(f"Embedding {len(chunks)} text and visual chunks...", flush=True)
    embeddings, index_tokens = baseline.embed_texts(client, [chunk.text for chunk in chunks])
    baseline.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    with output_file.open("x", encoding="utf-8") as output:
        for question in questions:
            print(f"Processing {question['id']}...", flush=True)
            record: dict[str, Any] = {
                "experiment": "multimodal_rag",
                "question_id": question["id"],
                "question": question["question"],
                "model": baseline.MODEL,
                "vision_model": VISION_MODEL,
                "embedding_model": baseline.EMBEDDING_MODEL,
                "pdf_sha256": pdf_hash,
                "system_prompt_sha256": hashlib.sha256(
                    baseline.SYSTEM_PROMPT.encode("utf-8")
                ).hexdigest(),
                "pages_processed": pages,
                "text_top_k": args.text_top_k,
                "visual_top_k": args.visual_top_k,
                "max_images": args.max_images,
                "index_embedding_tokens": index_tokens,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            try:
                record.update(
                    answer_question(
                        client, question, chunks, embeddings,
                        args.text_top_k, args.visual_top_k, args.max_images,
                    )
                )
                record["status"] = "success"
            except APIError as error:
                failures += 1
                message = api_error_message(error)
                record.update({"status": "error", "answer": None, "error": message})
                print(f"Error for {question['id']}: {message}", flush=True)
            except (OSError, ValueError) as error:
                failures += 1
                message = str(error).replace(baseline.API_KEY, "[REDACTED]")
                record.update({"status": "error", "answer": None, "error": message})
                print(f"Error for {question['id']}: {message}", flush=True)
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
    print(f"Results saved to: {output_file}")
    if failures:
        raise RuntimeError(f"{failures} question(s) failed; see {output_file}.")


if __name__ == "__main__":
    try:
        main()
    except APIError as error:
        raise SystemExit(api_error_message(error)) from None
