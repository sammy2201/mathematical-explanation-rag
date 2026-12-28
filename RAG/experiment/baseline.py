import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError, OpenAI
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
TEXTBOOK_FILE = DATA_DIR / "Maths_Text_book.pdf"
QUESTIONS_FILE = DATA_DIR / "questions.json"
SYSTEM_PROMPT_FILE = PROJECT_ROOT / "system_prompt.txt"

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
OUTPUT_FILE = RESULTS_DIR / "rag_answers.jsonl"

load_dotenv(PROJECT_ROOT / ".env")
SYSTEM_PROMPT = SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_WORDS = 700
CHUNK_OVERLAP_WORDS = 100
RETRIEVAL_COUNT = 4
EMBEDDING_BATCH_SIZE = 64


@dataclass(frozen=True)
class TextChunk:
    page_number: int
    text: str
    chunk_id: str = ""


def load_questions() -> list[dict[str, Any]]:
    with QUESTIONS_FILE.open(encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Questions file must contain a non-empty JSON list.")

    ids: set[str] = set()
    for question in questions:
        if not isinstance(question, dict) or not all(
            key in question for key in ("id", "question")
        ):
            raise ValueError(f"Invalid question format: {question}")
        if not all(
            isinstance(question[key], str) and question[key].strip()
            for key in ("id", "question")
        ):
            raise ValueError(f"Question fields must be non-empty strings: {question}")
        if question["id"] in ids:
            raise ValueError(f"Duplicate question ID: {question['id']}")
        ids.add(question["id"])

    return questions


def extract_textbook_chunks(max_pages: int | None = None) -> list[TextChunk]:
    if not TEXTBOOK_FILE.is_file():
        raise FileNotFoundError(f"Textbook PDF not found: {TEXTBOOK_FILE}")

    reader = PdfReader(str(TEXTBOOK_FILE))
    chunks: list[TextChunk] = []
    step = CHUNK_WORDS - CHUNK_OVERLAP_WORDS

    pages = reader.pages if max_pages is None else reader.pages[:max_pages]
    for page_number, page in enumerate(pages, start=1):
        page_text = page.extract_text() or ""
        words = page_text.split()
        chunk_number = 0
        for start in range(0, len(words), step):
            chunk_words = words[start : start + CHUNK_WORDS]
            if start > 0 and len(chunk_words) <= CHUNK_OVERLAP_WORDS:
                break
            if chunk_words:
                chunk_number += 1
                chunks.append(
                    TextChunk(
                        page_number,
                        " ".join(chunk_words),
                        f"text-p{page_number:04d}-{chunk_number:03d}",
                    )
                )

    if not chunks:
        raise ValueError(
            "No selectable text was extracted from the textbook PDF. "
            "If it is scanned, OCR it before running the RAG experiment."
        )

    return chunks


def embed_texts(client: OpenAI, texts: list[str]) -> tuple[list[list[float]], int]:
    embeddings: list[list[float]] = []
    total_tokens = 0

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        if len(response.data) != len(batch):
            raise RuntimeError("Embedding response count did not match input count.")
        embeddings.extend(item.embedding for item in response.data)
        if response.usage:
            total_tokens += response.usage.total_tokens

    return embeddings, total_tokens


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot_product / (left_norm * right_norm)


def retrieve_chunks(
    query_embedding: list[float],
    chunks: list[TextChunk],
    chunk_embeddings: list[list[float]],
) -> list[tuple[TextChunk, float]]:
    ranked = (
        (chunk, cosine_similarity(query_embedding, embedding))
        for chunk, embedding in zip(chunks, chunk_embeddings)
    )
    return sorted(ranked, key=lambda item: item[1], reverse=True)[:RETRIEVAL_COUNT]


def generate_answer(
    client: OpenAI,
    question: dict[str, str],
    chunks: list[TextChunk],
    chunk_embeddings: list[list[float]],
) -> dict[str, Any]:
    start_time = time.perf_counter()
    query_embeddings, embedding_tokens = embed_texts(client, [question["question"]])
    retrieved = retrieve_chunks(query_embeddings[0], chunks, chunk_embeddings)

    context = "\n\n".join(
        f"[Page {chunk.page_number}]\n{chunk.text}"
        for chunk in (item[0] for item in retrieved)
    )
    response = client.responses.create(
        model=MODEL,
        instructions=SYSTEM_PROMPT,
        input=(
            f"{question['question']}\n\n"
            f"Retrieved textbook excerpts:\n{context}"
        ),
        temperature=0,
        max_output_tokens=1200,
    )

    return {
        "answer": response.output_text.strip(),
        "latency_seconds": round(time.perf_counter() - start_time, 3),
        "usage": {
            "embedding_tokens": embedding_tokens,
            "input_tokens": response.usage.input_tokens if response.usage else None,
            "output_tokens": response.usage.output_tokens if response.usage else None,
            "total_tokens": (
                embedding_tokens + response.usage.total_tokens
                if response.usage
                else None
            ),
        },
        "retrieved_pages": [
            {"page": chunk.page_number, "score": round(score, 4)}
            for chunk, score in retrieved
        ],
        "retrieved_chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "content_type": "text",
                "page_number": chunk.page_number,
                "image_path": None,
                "text": chunk.text,
                "score": score,
            }
            for chunk, score in retrieved
        ],
    }


def run_experiment() -> None:
    if not API_KEY:
        raise ValueError("OPENAI_API_KEY is missing from the root .env file.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Move it or rename it before running again."
        )

    client = OpenAI(api_key=API_KEY)
    questions = load_questions()
    chunks = extract_textbook_chunks()
    print(f"Extracted {len(chunks)} textbook chunks; creating embedding index...")
    chunk_embeddings, index_tokens = embed_texts(
        client, [chunk.text for chunk in chunks]
    )

    successful = 0
    with OUTPUT_FILE.open("x", encoding="utf-8") as output:
        for index, question in enumerate(questions, start=1):
            print(f"[{index}/{len(questions)}] Processing {question['id']}...")
            try:
                result = generate_answer(client, question, chunks, chunk_embeddings)
                record = {
                    "experiment": "text_only_rag",
                    "question_id": question["id"],
                    "question": question["question"],
                    "answer": result["answer"],
                    "model": MODEL,
                    "embedding_model": EMBEDDING_MODEL,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "latency_seconds": result["latency_seconds"],
                    "usage": result["usage"],
                    "index_embedding_tokens": index_tokens,
                    "retrieved_pages": result["retrieved_pages"],
                    "retrieved_chunks": result["retrieved_chunks"],
                    "status": "success",
                }
                successful += 1
                print(f"Completed in {result['latency_seconds']} seconds.")
            except Exception as error:
                error_message = (
                    f"OpenAI request failed ({type(error).__name__}, "
                    f"HTTP status: {getattr(error, 'status_code', None)})."
                    if isinstance(error, APIError)
                    else str(error).replace(API_KEY, "[REDACTED]")
                )
                record = {
                    "experiment": "text_only_rag",
                    "question_id": question["id"],
                    "question": question["question"],
                    "answer": None,
                    "model": MODEL,
                    "embedding_model": EMBEDDING_MODEL,
                    "index_embedding_tokens": index_tokens,
                    "status": "error",
                    "error": error_message,
                }
                print(f"Error: {error_message}")

            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()

    print("\n--------------------------------")
    print("RAG EXPERIMENT COMPLETED")
    print("--------------------------------")
    print(f"Textbook chunks: {len(chunks)}")
    print(f"Index embedding tokens: {index_tokens}")
    print(f"Total questions: {len(questions)}")
    print(f"Successful answers: {successful}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    run_experiment()
