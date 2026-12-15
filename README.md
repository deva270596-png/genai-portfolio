# Gen AI Portfolio: RAG, a Tool-Using Agent, and an LLM API Service

Three small, tested projects that fit together, built in Python on top of the Claude API:

| Folder | What it is |
|---|---|
| `rag_qa/` | Retrieval-augmented question answering over documents: chunking, embeddings, FAISS vector search, cited answers, and a retrieval evaluation. |
| `agent/` | An agent that decides when to call tools (calculator, knowledge-base search, date) using Claude's tool-use API, with error handling and a step limit. |
| `service/` | A FastAPI service that exposes both over HTTP, packaged in Docker and ready to deploy to AWS. |

The sample knowledge base is a fictional product's support handbook (`data/docs/`, 8 short documents).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                   # 21 tests, no API key or network needed
python -m rag_qa.cli eval                   # retrieval metrics
python -m rag_qa.cli ask "How many days do I have to request a refund?"
uvicorn service.main:app --reload           # http://localhost:8000/docs
```

Without an API key the answer step falls back to an offline extractive generator
(it returns the best-matching sentences with a citation). To get real generated
answers and to enable the agent:

```bash
export ANTHROPIC_API_KEY=...                # optional: ANTHROPIC_MODEL=<model id>
python -m agent.cli "If I paid 12 days ago for the Pro plan, can I still get a refund?"
```

Docker:

```bash
docker build -t genai-portfolio .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY genai-portfolio
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "What uptime does Acme guarantee?"}'
```

Deployment notes for AWS are in [`docs/AWS_DEPLOY.md`](docs/AWS_DEPLOY.md).

## How the RAG pipeline works

```
documents -> chunks -> vectors -> FAISS index
                                      |
question -> vector -> top-k chunks ---+--> Claude (or fallback) -> answer + [citations]
```

1. **Load** `.md`, `.txt` and `.pdf` files.
2. **Chunk** on paragraph boundaries into passages of at most 600 characters.
3. **Embed** each chunk. Default `tfidf` runs offline; the optional `sbert` embedder uses neural sentence embeddings.
4. **Index** the unit-length vectors in FAISS (`IndexFlatIP`, so inner product equals cosine similarity).
5. **Retrieve** the top-k chunks for a question.
6. **Generate** an answer that may use only those passages and must cite them as `[1]`, `[2]`.

## Evaluation

`python -m rag_qa.cli eval` scores retrieval on `data/eval_set.json` (12 labelled questions):

| Metric | Result |
|---|---|
| hit@3 (expected document in top 3) | 1.00 |
| MRR (rank of the first correct chunk) | 1.00 |

Read these numbers with care: the corpus is only 8 short documents, the questions are
simple, and the default TF-IDF embedder matches on shared words. A larger, messier corpus
needs a bigger eval set and the `sbert` embedder. The harness is what carries over: change
the data, rerun, compare.

## Design notes and limits

- **Grounding:** the generator prompt tells Claude to answer only from the numbered passages and to say "I do not know" otherwise.
- **Tool errors:** a failing tool does not crash the agent. The error goes back to Claude as a `tool_result` with `is_error`, so it can recover or explain.
- **Safe calculator:** arithmetic is parsed with `ast`, never `eval()`.
- **Tests without network:** the Claude client is injected, so tests use scripted fake clients and run in about a second.
- **Not covered:** no authentication on the HTTP service, no streaming, no conversation memory, no re-ranking. `embedder.pkl` is a pickle file: only load index folders you built yourself.
- **`sbert` embedder:** implemented but not part of the automated tests.

## Layout

```
rag_qa/    loader, chunking, embeddings, pipeline, generator, evaluate, cli
agent/     tools, agent loop, cli
service/   FastAPI app and entry point
tests/     pytest suite for all three
data/      sample documents and the evaluation set
```
