import json
import os
import time
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from openai import APIError, OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = PROJECT_ROOT / "data" / "questions.json"
SYSTEM_PROMPT_FILE = PROJECT_ROOT / "system_prompt.txt"

RESULTS_DIR = EXPERIMENT_DIR / "results"
OUTPUT_FILE = RESULTS_DIR / "baseline_answers.jsonl"

load_dotenv(PROJECT_ROOT / ".env")
SYSTEM_PROMPT = SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY is missing from the root .env file.")

client = OpenAI(api_key=API_KEY)


def load_questions():

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Questions file must contain a non-empty JSON list.")

    ids = set()

    for question in questions:

        if not isinstance(question, dict) or not all(
            key in question for key in ["id", "question"]
        ):
            raise ValueError(f"Invalid question format: {question}")

        if question["id"] in ids:
            raise ValueError(f"Duplicate question ID: {question['id']}")

        ids.add(question["id"])

    return questions


def generate_answer(question):

    start_time = time.perf_counter()

    response = client.responses.create(
        model=MODEL,
        instructions=SYSTEM_PROMPT,
        input=question["question"],
        temperature=0,
        max_output_tokens=1200
    )

    latency = round(time.perf_counter() - start_time, 3)

    answer = response.output_text.strip()

    return {
        "answer": answer,
        "latency_seconds": latency,
        "usage": {
            "input_tokens": response.usage.input_tokens if response.usage else None,
            "output_tokens": response.usage.output_tokens if response.usage else None,
            "total_tokens": response.usage.total_tokens if response.usage else None
        }
    }


def run_experiment():

    questions = load_questions()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Move it or rename it before running again."
        )

    successful = 0

    with open(OUTPUT_FILE, "x", encoding="utf-8") as output:

        for index, question in enumerate(questions, start=1):

            print(
                f"[{index}/{len(questions)}] "
                f"Processing {question['id']}..."
            )

            try:

                result = generate_answer(question)

                record = {
                    "experiment": "baseline_without_rag",
                    "question_id": question["id"],
                    "question": question["question"],
                    "answer": result["answer"],
                    "model": MODEL,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "latency_seconds": result["latency_seconds"],
                    "usage": result["usage"],
                    "retrieved_chunks": [],
                    "status": "success"
                }

                successful += 1

                print(
                    f"Completed in {result['latency_seconds']} seconds."
                )

            except Exception as error:

                error_message = (
                    f"OpenAI request failed ({type(error).__name__}, "
                    f"HTTP status: {getattr(error, 'status_code', None)})."
                    if isinstance(error, APIError)
                    else str(error).replace(API_KEY, "[REDACTED]")
                )
                record = {
                    "experiment": "baseline_without_rag",
                    "question_id": question["id"],
                    "question": question["question"],
                    "answer": None,
                    "model": MODEL,
                    "retrieved_chunks": [],
                    "status": "error",
                    "error": error_message
                }

                print(f"Error: {error_message}")

            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()

    print("\n--------------------------------")
    print("BASELINE EXPERIMENT COMPLETED")
    print("--------------------------------")
    print(f"Total questions: {len(questions)}")
    print(f"Successful answers: {successful}")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    run_experiment()