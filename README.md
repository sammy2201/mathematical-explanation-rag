# Textbook RAG experiment

Compare standalone model generation with multimodal RAG using a Class 10
mathematics textbook. The repository also contains a text-only RAG
implementation as a supplemental condition; it is not part of the reported
standalone-versus-multimodal comparison.

## How the comparison works

- **LLM baseline:** sends each question to the model without textbook excerpts.
- **Text-only RAG (supplemental):** extracts the PDF text, splits each page into
  chunks of up to 700 words with 100-word overlap, and embeds those chunks. For
  each question, it retrieves the four most similar chunks by cosine similarity
  and appends them to the question. This implementation is available for
  additional analysis but is not part of the reported comparison.
- **Multimodal RAG:** renders complete PDF pages at 180 DPI and uses a vision
  model to describe diagrams, graphs, equations, and labels without repeating
  ordinary paragraphs. It embeds these descriptions alongside the same text
  chunks, retrieves up to three text chunks and two visual descriptions
  separately by cosine similarity, and combines them. It sends at most two
  distinct original page images, only from retrieved visual descriptions.

The standalone, text-only RAG, and multimodal scripts use the same questions,
answer model, system prompt
([`system_prompt.txt`](./system_prompt.txt)), temperature (`0`), and output
token limit (`1200`). The retrieval conditions additionally provide excerpts
and PDF page numbers; multimodal RAG also provides images and may retrieve
visual descriptions. The shared prompt requests citations when excerpts are
provided; it does not guarantee their correctness. The scripts do not
automatically score answers or establish that any condition is more accurate.

## Setup

From the project root, create and activate a virtual environment and install
the pinned dependencies for all experiment scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r RAG/requirements.txt
```

In VS Code, select `.venv/bin/python` with **Python: Select Interpreter**.

Add your OpenAI API key to the root `.env` file. If the file already exists,
edit it instead of replacing it:

```dotenv
OPENAI_API_KEY=your_api_key
```

Do not commit or share the key. Optional settings in the same file:

| Variable | Default | Used for |
| --- | --- | --- |
| `OPENAI_MODEL` | `gpt-4.1-mini` | Answers in all experiment scripts |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | RAG retrieval |
| `OPENAI_VISION_MODEL` | `OPENAI_MODEL` | Page descriptions for multimodal RAG |

Use vision-capable models for both `OPENAI_VISION_MODEL` and `OPENAI_MODEL` when
running multimodal RAG. All experiment scripts send questions to OpenAI.
Retrieval conditions send textbook text and retrieved excerpts; multimodal RAG
also sends page images and visual descriptions. These requests may incur
significant charges, especially when processing the entire textbook.

### Reproducibility and historical runs

The current reproducibility environment is the Docker image defined by
[`Dockerfile`](./Dockerfile): Python 3.13.5 with the exact direct dependency
versions listed in [`RAG/requirements.txt`](./RAG/requirements.txt). The local
virtual-environment setup uses the same pinned requirements.

This current environment must not be assumed to be the environment used for
historical paper runs. The original runs were completed before the Docker image
and exact dependency pins were added, and their complete interpreter and
dependency metadata is not recorded here. Existing historical results should
therefore be described as historical results, not as Docker-reproduced runs.
Use the current Docker image for new runs whose environment needs to be
reproduced.

### Docker

The included [`Dockerfile`](./Dockerfile) uses Python 3.13.5 and installs the
dependencies from [`RAG/requirements.txt`](./RAG/requirements.txt). Build the
image from the project root:

```bash
docker build -t textbook-rag .
```

Pass the local `.env` file at runtime; it is excluded from the image:

```bash
docker run --rm --env-file .env textbook-rag
```

The default command runs the text-only RAG experiment. Override it to run
another existing experiment, for example:

```bash
docker run --rm --env-file .env textbook-rag \
  python LLM/experiment/baseline.py
```

Results and processed multimodal data are generated inside the container.
Mount the output directories when you need to keep results or processed data
on the host:

```bash
docker run --rm --env-file .env \
  -v "$PWD/LLM/results:/app/LLM/results" \
  -v "$PWD/RAG/results:/app/RAG/results" \
  -v "$PWD/data/processed:/app/data/processed" \
  textbook-rag python LLM/experiment/baseline.py
```

## Run

From the project root, with the virtual environment activated:

```bash
python LLM/experiment/baseline.py
python RAG/experiment/baseline.py
```

First render and describe the **first five PDF pages**, without running the
question experiment:

```bash
python RAG/experiment/multimodal_rag.py --max-pages 5 --prepare-only
```

Then run the multimodal experiment against those pages:

```bash
python RAG/experiment/multimodal_rag.py --max-pages 5
```

This is a pipeline and cost check, not a comparable full-textbook evaluation:
questions may not be answerable from those pages. Once satisfied, process the
entire textbook:

```bash
python RAG/experiment/multimodal_rag.py --full
```

Add `--prepare-only` to either multimodal command to render and describe pages
without running the question experiment. The page limit and `--full` are
mutually exclusive and one is required. PDF page numbers are 1-based positions
in the PDF, not necessarily printed textbook page numbers.

Use `--text-top-k`, `--visual-top-k`, and `--max-images` to override the
multimodal defaults of 3, 2, and 2, respectively. All must be positive integers;
the chosen limits are recorded in the results. You can also run the entry point
as `python -m RAG.experiment.multimodal_rag` with the same arguments. The
`RAG/experiment/multimodal.py` and
`RAG/experiment/visual/multimodal_rag.py` entry points remain available.

RAG requires selectable text in [`data/Maths_Text_book.pdf`](./data/Maths_Text_book.pdf).
If no text can be extracted from the selected pages, OCR the PDF before running.
Text extraction may not preserve every mathematical symbol; visual descriptions
and answers can also contain errors, so inspect them.

Multimodal preprocessing saves page PNGs to `data/processed/pages/` and
descriptions, model identifiers, token usage, and provenance to
`data/processed/visual_descriptions.jsonl`. Completed page images and
description records are written atomically, allowing completed pages to be
reused after an interruption. Cached records are checked against the PDF hash, configured
vision model, description prompt, DPI, and page paths; incompatible records
or images cause an error rather than being silently reused. Preserve or move
the processed directory to rebuild it after changing these inputs, including
the updated visual prompt. Malformed files from an earlier interrupted run
must likewise be preserved or moved before rebuilding; they are not silently
truncated. Pages explicitly described as having no visual content remain in
the descriptions file but are not indexed as visual chunks. Do not run multiple
preprocessing jobs concurrently against the same directory.

Both RAG conditions rebuild the in-memory embedding index on each run;
embeddings are not cached. Test mode embeds only chunks from its selected pages.

## Questions and results

Edit [`data/questions.json`](./data/questions.json) to change the questions.
It must be a non-empty JSON list with a unique `id` and a `question` for each
entry:

```json
[
  {
    "id": "Q01",
    "question": "What is a quadratic equation?"
  }
]
```

Results are written one JSON object per line:

- `LLM/results/baseline_answers.jsonl`
- `RAG/results/rag_answers.jsonl`
- `RAG/results/multimodal_test_5_answers.jsonl` (for the five-page test)
- `RAG/results/multimodal_answers.jsonl` (for `--full`)

Match records by `question_id` to compare answers. Successful records include
the answer, model, latency, and token usage; RAG records also include retrieved
chunk IDs, contents, types, PDF page numbers, image paths where applicable, and
similarity scores. Multimodal records additionally include the PDF and system
prompt hashes, selected page count, retrieval limits, the page images actually
sent, model identifiers, and actual response model. Review records with
`"status": "error"` before comparing results. RAG
latency includes question embedding and answer generation, but not initial
rendering, description, or textbook indexing.

New text-only result records use `"experiment": "text_only_rag"`. Older files
may contain the previous `"baseline_with_rag"` identifier; they are not changed.

The RAG `index_embedding_tokens` value is the total for that run's index and
is repeated on each record, so count it only once per run. In text-only RAG,
per-answer `usage.total_tokens` includes question embedding and response
tokens. In multimodal RAG, `usage.total_tokens` is response usage only and
`usage.embedding_tokens` separately records question-embedding usage. Neither
includes indexing or page-description costs; description usage is recorded per
page in the descriptions file.

Existing output files are not overwritten. Move or rename them before rerunning
an experiment. Generated result files, processed data, and `.env` are ignored
by Git.

Run the offline multimodal tests with:

```bash
python -m unittest discover -s RAG/tests -v
```
