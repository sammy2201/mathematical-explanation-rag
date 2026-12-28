import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
TEXTBOOK_FILE = DATA_DIR / "Maths_Text_book.pdf"
QUESTIONS_FILE = DATA_DIR / "questions.json"
SYSTEM_PROMPT_FILE = PROJECT_ROOT / "system_prompt.txt"

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

load_dotenv(PROJECT_ROOT / ".env")
SYSTEM_PROMPT = SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_WORDS = 700
CHUNK_OVERLAP_WORDS = 100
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
