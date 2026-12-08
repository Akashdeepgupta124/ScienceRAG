# ScienceRAG

Writes new CBSE Class 10 Science practice papers from past board papers. It is a retrieval-augmented generation (RAG) system that runs entirely on one computer, with RAGAS evaluation, tracing and a dashboard.

![A generated paper, with the past questions behind each question](docs/builder.png)

## What it does

- Plans a 10-question, 22-mark paper in the board pattern, balanced across physics, chemistry and biology.
- Finds related past questions with hybrid search, and gives them to a local model as examples.
- Writes each question with its answer, and shows which past questions it came from.
- Scores the results with RAGAS, using a local judge.
- Records every search, prompt, reply, retry and GPU reading, and shows them on a dashboard.

## How it works

```mermaid
flowchart LR
    A[Past papers] --> B[Clean and split]
    B --> C[(ChromaDB)]
    B --> D[BM25 index]
    P[Plan the paper] --> R[Retrieve]
    C --> R
    D --> R
    R --> G[Write with qwen3:4b]
    G -->|unusable reply| G
    G --> W[Web page]
    G --> E[RAGAS scores]
    R -.-> T[(SQLite traces)]
    G -.-> T
    E -.-> T
    T --> H[Dashboard]
```

| Step | Approach | Code |
|---|---|---|
| Clean | Splits OCR text into questions, removes duplicates and rejects damaged ones | [cleaning/](qbuilder/cleaning) |
| Plan | Scales the 39-question board pattern down to 10 | [plan.py](qbuilder/plan.py) |
| Retrieve | BM25 and embeddings, merged with weighted reciprocal rank fusion, then maximal marginal relevance to avoid repeats | [search.py](qbuilder/search.py), [store.py](qbuilder/store.py) |
| Generate | Output limited to a JSON schema, with reasoning before the answer. The code sets the marks, option order and answer letter | [generate.py](qbuilder/generate.py) |
| Evaluate | Five RAGAS metrics, plus novelty and chapter checks | [evaluate.py](qbuilder/evaluate.py), [judge.py](qbuilder/judge.py) |
| Observe | Nested spans in SQLite | [trace.py](qbuilder/trace.py), [report.py](qbuilder/report.py) |

## Results

Mean scores for 12 generated questions, with `qwen3:4b` as both writer and judge:

| Metric | Score (0 to 1) |
|---|---|
| Context relevance | 0.96 |
| Groundedness | 0.88 |
| Answer relevancy | 0.79 |
| Context precision | 0.26 |
| Faithfulness | 0.11 |

This is a small sample, so use the scores to compare runs rather than as proof of quality.

- **RAGAS does not check the science.** One question named cytokinin, not auxin, as the cause of apical dominance. It still scored 0.94 for answer relevancy and 1.00 for groundedness.
- **Low faithfulness is expected.** The sources are past questions, which contain few facts for an answer to be faithful to.
- **The novelty check finds near copies.** Two of the 12 questions were almost the same as a past question.

![The dashboard](docs/dashboard.png)

Each run can be opened to see its steps, prompts, replies and GPU use:

![The steps of one run](docs/run.png)

## Run it

You need Python 3.12 and [Ollama](https://ollama.com). It was built on Windows 11 with a 6 GB NVIDIA GPU.

```
ollama pull qwen3:4b
ollama pull nomic-embed-text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**The past papers are not included**, because they are not mine to publish. Put your own copies, converted to Markdown, in `output_english/<collection>/<paper>/<paper>.md`. Describe the question layout of each collection in `PATTERNS` in [cleaning/\_\_main\_\_.py](qbuilder/cleaning/__main__.py). Then run:

```
.venv\Scripts\python -m qbuilder.cleaning
.venv\Scripts\python -m qbuilder.server
```

The paper builder opens at `http://127.0.0.1:8000`, and the dashboard is at `/dashboard`.

The tests need neither the papers nor Ollama:

```
.venv\Scripts\python -m pytest
```

## Limitations

- A 4B model makes mistakes in science. In a manual check of 30 questions, about half were usable, so every question needs a human review.
- It does not produce diagrams or "OR" choices.
- Some past questions are cut off by OCR errors that the cleaning step misses.

## Next steps

- Add textbook content as a source of facts.
- Reject near copies automatically.
