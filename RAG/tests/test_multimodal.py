import contextlib
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pymupdf
from openai import APIError

from RAG.experiment.visual import multimodal_rag as multimodal

baseline = multimodal.baseline


class FakeClient:
    def __init__(self) -> None:
        self.responses = self
        self.embeddings = self
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if "input" in kwargs and isinstance(kwargs["input"], list):
            if kwargs["input"] and isinstance(kwargs["input"][0], str):
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(embedding=[1.0, float(index + 1)])
                        for index in range(len(kwargs["input"]))
                    ],
                    usage=SimpleNamespace(total_tokens=len(kwargs["input"])),
                )
        return SimpleNamespace(
            status="completed",
            output_text="Visible equation x + 1 = 2." if
            kwargs["instructions"] == multimodal.VISUAL_PROMPT else "x = 1 [Page 1]",
            model="fake-model-version",
            usage=SimpleNamespace(input_tokens=8, output_tokens=4, total_tokens=12),
        )


class MultimodalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.pdf = self.data / "Maths_Text_book.pdf"
        with pymupdf.open() as document:
            for text in ("Quadratic equation x squared", "Geometry triangle"):
                page = document.new_page()
                page.insert_text((72, 72), text)
            document.save(str(self.pdf))
        processed = self.data / "processed"
        patches = (
            patch.object(baseline, "PROJECT_ROOT", self.root),
            patch.object(baseline, "TEXTBOOK_FILE", self.pdf),
            patch.object(baseline, "RESULTS_DIR", self.root / "results"),
            patch.object(baseline, "API_KEY", "fake-test-key"),
            patch.object(multimodal, "PROCESSED_DIR", processed),
            patch.object(multimodal, "PAGES_DIR", processed / "pages"),
            patch.object(multimodal, "DESCRIPTIONS_FILE", processed / "visual_descriptions.jsonl"),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.client = FakeClient()

    def prepare(self, count: int):
        with pymupdf.open(str(self.pdf)) as document:
            return multimodal.prepare_pages(
                self.client, document, count, multimodal.file_hash(self.pdf)
            )

    def test_limit_resume_and_incompatible_cache(self) -> None:
        records = self.prepare(1)
        self.assertEqual(len(records), 1)
        self.assertTrue(multimodal.page_image_path(1).exists())
        self.assertFalse(multimodal.page_image_path(2).exists())
        first_image = multimodal.page_image_path(1).read_bytes()
        self.prepare(1)
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(first_image, multimodal.page_image_path(1).read_bytes())
        self.assertEqual(len(self.prepare(2)), 2)
        self.assertEqual(len(self.client.calls), 2)
        self.assertEqual(len(multimodal.DESCRIPTIONS_FILE.read_text().splitlines()), 2)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            multimodal.load_descriptions("different-pdf", 2)
        multimodal.page_image_path(1).write_bytes(b"not the rendered page")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.prepare(1)

    def test_incomplete_description_can_be_retried(self) -> None:
        with patch.object(
            self.client,
            "create",
            return_value=SimpleNamespace(status="incomplete"),
        ):
            with self.assertRaisesRegex(ValueError, "not completed"):
                self.prepare(1)
        self.assertFalse(multimodal.DESCRIPTIONS_FILE.exists())
        self.assertEqual(len(self.prepare(1)), 1)

    def test_interrupted_description_write_preserves_previous_records(self) -> None:
        self.prepare(1)
        original = multimodal.DESCRIPTIONS_FILE.read_bytes()
        with patch.object(multimodal.os, "replace", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.prepare(2)
        self.assertEqual(multimodal.DESCRIPTIONS_FILE.read_bytes(), original)
        self.assertEqual(len(self.prepare(2)), 2)

    def test_interrupted_image_write_can_be_retried(self) -> None:
        with patch.object(multimodal.os, "link", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.prepare(1)
        self.assertFalse(multimodal.page_image_path(1).exists())
        self.assertEqual(len(self.prepare(1)), 1)

    def test_mixed_retrieval_and_images_are_attached_to_page(self) -> None:
        descriptions = self.prepare(1)
        chunks = multimodal.build_chunks(1, descriptions)
        self.assertEqual({chunk.content_type for chunk in chunks}, {"text", "visual_description"})
        result = multimodal.answer_question(
            self.client,
            {"question": "Find x"},
            chunks,
            [[1.0, 0.0], [1.0, 0.0]],
        )
        self.assertEqual(len(result["retrieved_chunks"]), 2)
        self.assertEqual(
            {item["chunk_id"] for item in result["retrieved_chunks"]},
            {"text-p0001-001", "visual-p0001"},
        )
        self.assertTrue(all(item["page_number"] == 1 for item in result["retrieved_chunks"]))
        self.assertTrue(all(item["image_path"].endswith("page_0001.png") for item in result["retrieved_chunks"]))
        call = self.client.calls[-1]
        self.assertEqual(call["instructions"], baseline.SYSTEM_PROMPT)
        content = call["input"][0]["content"]
        self.assertEqual(sum(part["type"] == "input_image" for part in content), 1)
        self.assertEqual(content[-2]["text"], "Original PDF page 1:")
        self.assertTrue(content[-1]["image_url"].startswith("data:image/png;base64,"))

    def test_multiple_pages_are_labelled_and_text_baseline_keeps_metadata(self) -> None:
        descriptions = self.prepare(2)
        chunks = multimodal.build_chunks(2, descriptions)
        multimodal.answer_question(
            self.client,
            {"question": "Find x"},
            chunks,
            [[1.0, 0.0] for _ in chunks],
        )
        content = self.client.calls[-1]["input"][0]["content"]
        labels = [part["text"] for part in content if part["type"] == "input_text"]
        self.assertIn("Original PDF page 1:", labels)
        self.assertIn("Original PDF page 2:", labels)
        self.assertEqual(sum(part["type"] == "input_image" for part in content), 2)

        text_chunks = baseline.extract_textbook_chunks(max_pages=1)
        result = baseline.generate_answer(
            self.client, {"question": "Find x"}, text_chunks, [[1.0, 0.0]]
        )
        self.assertEqual(result["retrieved_chunks"][0]["chunk_id"], "text-p0001-001")
        self.assertEqual(result["retrieved_chunks"][0]["content_type"], "text")
        self.assertIsNone(result["retrieved_chunks"][0]["image_path"])

    def test_separate_ranking_and_configurable_limits(self) -> None:
        chunks = [
            multimodal.Chunk(f"text-{n}", "text", n, f"page{n}", "text")
            for n in range(1, 6)
        ] + [
            multimodal.Chunk(f"visual-{n}", "visual_description", n, f"page{n}", "visual")
            for n in range(1, 4)
        ]
        embeddings = [[1.0, float(n)] for n in range(5)] + [
            [1.0, 5.0], [1.0, 3.0], [1.0, 1.0]
        ]
        retrieved = multimodal.retrieve([1.0, 0.0], chunks, embeddings)
        self.assertEqual(
            [chunk.chunk_id for chunk, _ in retrieved],
            ["text-1", "text-2", "text-3", "visual-3", "visual-2"],
        )
        self.assertTrue(all(isinstance(score, float) for _, score in retrieved))
        limited = multimodal.retrieve([1.0, 0.0], chunks, embeddings, 1, 1)
        self.assertEqual([chunk.chunk_id for chunk, _ in limited], ["text-1", "visual-3"])

    def test_only_visual_pages_are_sent_and_image_limit_deduplicates(self) -> None:
        chunks = [
            multimodal.Chunk("text-1", "text", 1, "text-only.png", "text"),
            multimodal.Chunk("visual-2a", "visual_description", 2, "page2.png", "visual"),
            multimodal.Chunk("visual-2b", "visual_description", 2, "page2.png", "visual"),
            multimodal.Chunk("visual-3", "visual_description", 3, "page3.png", "visual"),
        ]
        with patch.object(multimodal, "image_data_url", return_value="data:image/png;base64,AA==") as image:
            result = multimodal.answer_question(
                self.client,
                {"question": "Find x"},
                chunks,
                [[1.0, 0.0] for _ in chunks],
                visual_top_k=3,
                max_images=1,
            )
        image.assert_called_once_with(self.root / "page2.png")
        self.assertEqual(
            result["sent_images"], [{"page_number": 2, "image_path": "page2.png"}]
        )
        self.assertEqual(len(result["retrieved_chunks"]), 4)

    def test_no_visual_content_is_not_embedded(self) -> None:
        descriptions = [{
            "page_number": 1,
            "image_path": "page.png",
            "description": multimodal.NO_VISUAL_CONTENT,
        }]
        chunks = multimodal.build_chunks(1, descriptions)
        self.assertTrue(chunks)
        self.assertTrue(all(chunk.content_type == "text" for chunk in chunks))

    def test_five_page_mode_and_independent_output(self) -> None:
        with pymupdf.open() as document:
            for number in range(6):
                document.new_page().insert_text((72, 72), f"Math page {number + 1}")
            document.save(str(self.data / "six_pages.pdf"))
        question = {"id": "Q1", "category": "test", "question": "Find x"}
        with (
            patch.object(baseline, "TEXTBOOK_FILE", self.data / "six_pages.pdf"),
            patch.object(multimodal, "OpenAI", return_value=self.client),
            patch.object(baseline, "load_questions", return_value=[question]),
            patch.object(sys, "argv", ["multimodal_rag.py", "--max-pages", "5"]),
        ):
            multimodal.main()
        result = json.loads(
            (baseline.RESULTS_DIR / "multimodal_test_5_answers.jsonl").read_text()
        )
        self.assertEqual(result["pages_processed"], 5)
        self.assertEqual((result["text_top_k"], result["visual_top_k"], result["max_images"]), (3, 2, 2))
        self.assertEqual(len(list(multimodal.PAGES_DIR.glob("*.png"))), 5)
        self.assertFalse(multimodal.page_image_path(6).exists())
        self.assertLessEqual(len(result["sent_images"]), 2)

    def test_five_page_prepare_only_skips_questions_and_embeddings(self) -> None:
        with pymupdf.open() as document:
            for number in range(6):
                document.new_page().insert_text((72, 72), f"Math page {number + 1}")
            document.save(str(self.data / "six_pages.pdf"))
        with (
            patch.object(baseline, "TEXTBOOK_FILE", self.data / "six_pages.pdf"),
            patch.object(multimodal, "OpenAI", return_value=self.client),
            patch.object(baseline, "load_questions") as questions,
            patch.object(baseline, "embed_texts") as embeddings,
            patch.object(multimodal, "answer_question") as answer,
            patch.object(
                sys, "argv",
                ["multimodal_rag.py", "--max-pages", "5", "--prepare-only"],
            ),
        ):
            multimodal.main()
        questions.assert_not_called()
        embeddings.assert_not_called()
        answer.assert_not_called()
        self.assertEqual(len(self.client.calls), 5)
        self.assertTrue(all(call["model"] == multimodal.VISION_MODEL for call in self.client.calls))
        self.assertTrue(all(call["instructions"] == multimodal.VISUAL_PROMPT for call in self.client.calls))
        self.assertTrue(all(call["input"][0]["content"][1]["type"] == "input_image" for call in self.client.calls))
        self.assertEqual(len(list(multimodal.PAGES_DIR.glob("*.png"))), 5)
        self.assertEqual(len(multimodal.DESCRIPTIONS_FILE.read_text().splitlines()), 5)
        self.assertFalse(multimodal.page_image_path(6).exists())
        self.assertFalse(baseline.RESULTS_DIR.exists())

    def test_visual_descriptions_use_configured_embedding_model(self) -> None:
        chunks = multimodal.build_chunks(1, self.prepare(1))
        descriptions = [chunk.text for chunk in chunks if chunk.content_type == "visual_description"]
        self.assertEqual(len(descriptions), 1)
        baseline.embed_texts(self.client, descriptions)
        call = self.client.calls[-1]
        self.assertEqual(call["model"], baseline.EMBEDDING_MODEL)
        self.assertEqual(call["input"], descriptions)

    def test_questions_without_category_work_in_all_conditions(self) -> None:
        question_file = self.data / "questions.json"
        question_file.write_text(
            json.dumps([{"id": "Q1", "question": "Find x"}]), encoding="utf-8"
        )
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-test-key"}):
            llm = importlib.import_module("LLM.experiment.baseline")
        llm_output = self.root / "llm-results" / "answers.jsonl"
        text_output = baseline.RESULTS_DIR / "rag_answers.jsonl"
        with (
            patch.object(llm, "QUESTIONS_FILE", question_file),
            patch.object(llm, "RESULTS_DIR", llm_output.parent),
            patch.object(llm, "OUTPUT_FILE", llm_output),
            patch.object(llm, "client", self.client),
            patch.object(baseline, "QUESTIONS_FILE", question_file),
            patch.object(baseline, "OUTPUT_FILE", text_output),
            patch.object(baseline, "OpenAI", return_value=self.client),
            patch.object(multimodal, "OpenAI", return_value=self.client),
            patch.object(sys, "argv", ["multimodal_rag.py", "--max-pages", "1"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            llm.run_experiment()
            baseline.run_experiment()
            multimodal.main()
        for output in (
            llm_output,
            text_output,
            baseline.RESULTS_DIR / "multimodal_test_1_answers.jsonl",
        ):
            with self.subTest(output=output):
                record = json.loads(output.read_text())
                self.assertEqual(record["question_id"], "Q1")
                self.assertEqual(record["status"], "success")
                self.assertNotIn("category", record)

    def test_entry_points_import_from_other_working_directory(self) -> None:
        project = Path(__file__).resolve().parents[2]
        for script in (
            project / "RAG/experiment/visual/multimodal_rag.py",
            project / "RAG/experiment/multimodal.py",
            project / "RAG/experiment/multimodal_rag.py",
        ):
            completed = subprocess.run(
                [sys.executable, str(script), "--help"],
                cwd=self.root, capture_output=True, text=True, check=True,
            )
            self.assertIn("--max-pages", completed.stdout)

        for module in (
            "RAG.experiment.multimodal",
            "RAG.experiment.multimodal_rag",
            "RAG.experiment.visual.multimodal_rag",
        ):
            completed = subprocess.run(
                [sys.executable, "-m", module, "--help"],
                cwd=project, capture_output=True, text=True, check=True,
            )
            self.assertIn("--prepare-only", completed.stdout)

        completed = subprocess.run(
            [
                sys.executable, "-c",
                "import sys; from pathlib import Path; "
                "sys.path.insert(0, sys.argv[1]); "
                "from RAG.experiment.visual import multimodal_rag as m; "
                "b = m.baseline; root = Path(sys.argv[1]); "
                "assert m.PROJECT_ROOT == b.PROJECT_ROOT == root; "
                "assert b.TEXTBOOK_FILE == root / 'data/Maths_Text_book.pdf'; "
                "assert b.QUESTIONS_FILE == root / 'data/questions.json'; "
                "assert b.SYSTEM_PROMPT_FILE == root / 'system_prompt.txt'; "
                "assert b.RESULTS_DIR == root / 'RAG/results'; "
                "assert m.PROCESSED_DIR == root / 'data/processed'; "
                "assert m.PAGES_DIR == root / 'data/processed/pages'; "
                "assert m.DESCRIPTIONS_FILE == root / 'data/processed/visual_descriptions.jsonl'; "
                "from LLM.experiment import baseline as llm; "
                "assert llm.PROJECT_ROOT == root; "
                "assert llm.QUESTIONS_FILE == b.QUESTIONS_FILE; "
                "assert llm.SYSTEM_PROMPT_FILE == b.SYSTEM_PROMPT_FILE; "
                "assert llm.RESULTS_DIR == root / 'LLM/results'",
                str(project),
            ],
            cwd=self.root, capture_output=True, text=True, check=True,
            env={**os.environ, "OPENAI_API_KEY": "fake-test-key"},
        )
        self.assertEqual(completed.returncode, 0)

    def test_text_only_identifier_in_success_and_error_records(self) -> None:
        questions = [
            {"id": "Q1", "category": "test", "question": "One"},
            {"id": "Q2", "category": "test", "question": "Two"},
        ]
        result = {
            "answer": "One",
            "latency_seconds": 0.1,
            "usage": {},
            "retrieved_pages": [],
            "retrieved_chunks": [],
        }
        output = baseline.RESULTS_DIR / "rag_answers.jsonl"
        with (
            patch.object(baseline, "OpenAI", return_value=self.client),
            patch.object(baseline, "OUTPUT_FILE", output),
            patch.object(baseline, "load_questions", return_value=questions),
            patch.object(baseline, "extract_textbook_chunks", return_value=[]),
            patch.object(baseline, "embed_texts", return_value=([], 0)),
            patch.object(baseline, "generate_answer", side_effect=[result, ValueError("failed")]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            baseline.run_experiment()
        records = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([record["status"] for record in records], ["success", "error"])
        self.assertTrue(all(record["experiment"] == "text_only_rag" for record in records))
        self.assertTrue(all("category" not in record for record in records))

    def test_all_conditions_share_answer_settings(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-test-key"}):
            llm = importlib.import_module("LLM.experiment.baseline")
        question = {"id": "Q1", "category": "test", "question": "Find x"}
        text_chunks = [baseline.TextChunk(1, "x + 1 = 2", "text-1")]
        multi_chunks = [multimodal.Chunk("text-1", "text", 1, "unused.png", "x + 1 = 2")]
        with patch.object(llm, "client", self.client):
            llm.generate_answer(question)
        baseline.generate_answer(self.client, question, text_chunks, [[1.0, 0.0]])
        result = multimodal.answer_question(
            self.client, question, multi_chunks, [[1.0, 0.0]]
        )
        answer_calls = [call for call in self.client.calls if "instructions" in call]
        self.assertEqual(len(answer_calls), 3)
        for field in ("model", "instructions", "temperature", "max_output_tokens"):
            self.assertEqual(answer_calls[0][field], answer_calls[1][field])
            self.assertEqual(answer_calls[0][field], answer_calls[2][field])
        self.assertEqual(result["sent_images"], [])

    def test_main_saves_separate_result_and_never_overwrites(self) -> None:
        question = {"id": "Q1", "question": "Find x"}
        with (
            patch.object(multimodal, "OpenAI", return_value=self.client),
            patch.object(baseline, "load_questions", return_value=[question]),
            patch.object(sys, "argv", ["multimodal.py", "--max-pages", "1"]),
        ):
            multimodal.main()
            output = baseline.RESULTS_DIR / "multimodal_test_1_answers.jsonl"
            original = output.read_text()
            result = json.loads(original)
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["pages_processed"], 1)
            self.assertEqual(result["model"], baseline.MODEL)
            self.assertTrue(result["retrieved_chunks"])
            self.assertNotIn("category", result)
            with self.assertRaises(FileExistsError):
                multimodal.main()
            self.assertEqual(output.read_text(), original)

    def test_rejects_bad_embedding_dimensions_and_incomplete_response(self) -> None:
        chunk = multimodal.Chunk("text-p0001-001", "text", 1, "page.png", "text")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            multimodal.retrieve([1.0], [chunk], [[1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "not completed"):
            multimodal.response_text(SimpleNamespace(status="incomplete"))

    def test_multimodal_error_without_category_is_recorded(self) -> None:
        question = {"id": "Q1", "question": "Find x"}
        with (
            patch.object(multimodal, "OpenAI", return_value=self.client),
            patch.object(baseline, "load_questions", return_value=[question]),
            patch.object(multimodal, "answer_question", side_effect=ValueError("failed")),
            patch.object(sys, "argv", ["multimodal_rag.py", "--max-pages", "1"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "1 question"):
                multimodal.main()
        output = baseline.RESULTS_DIR / "multimodal_test_1_answers.jsonl"
        record = json.loads(output.read_text())
        self.assertEqual(record["status"], "error")
        self.assertNotIn("category", record)

    def test_api_errors_do_not_expose_keys(self) -> None:
        question = {"id": "Q1", "category": "test", "question": "Find x"}
        error = APIError("fake-test-key", request=Mock(headers={}), body=None)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-test-key"}):
            llm = importlib.import_module("LLM.experiment.baseline")
        llm_output = self.root / "llm-results" / "baseline_answers.jsonl"
        with (
            patch.object(llm, "API_KEY", "fake-test-key"),
            patch.object(llm, "RESULTS_DIR", llm_output.parent),
            patch.object(llm, "OUTPUT_FILE", llm_output),
            patch.object(llm, "load_questions", return_value=[question]),
            patch.object(llm, "generate_answer", side_effect=error),
            contextlib.redirect_stdout(io.StringIO()) as console,
        ):
            llm.run_experiment()
        self.assertNotIn("fake-test-key", llm_output.read_text() + console.getvalue())
        self.assertNotIn("category", json.loads(llm_output.read_text()))

        output = baseline.RESULTS_DIR / "rag_answers.jsonl"
        with (
            patch.object(baseline, "OpenAI", return_value=self.client),
            patch.object(baseline, "OUTPUT_FILE", output),
            patch.object(baseline, "load_questions", return_value=[question]),
            patch.object(baseline, "extract_textbook_chunks", return_value=[]),
            patch.object(baseline, "embed_texts", return_value=([], 0)),
            patch.object(baseline, "generate_answer", side_effect=error),
            contextlib.redirect_stdout(io.StringIO()) as console,
        ):
            baseline.run_experiment()
        self.assertNotIn("fake-test-key", output.read_text() + console.getvalue())
        self.assertNotIn("fake-test-key", multimodal.api_error_message(error))


if __name__ == "__main__":
    unittest.main()
