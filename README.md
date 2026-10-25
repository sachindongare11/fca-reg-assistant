# FCA Handbook Q&A

A question-answering assistant for UK banking compliance that answers only from the FCA
Handbook and cites the exact provision for every statement it makes.

## The problem

Compliance teams answer questions like "when may we make a cold call?" or "who must hold
responsibility for our AML systems?" by finding the right provision among thousands. A
general-purpose chatbot is unusable for this: it answers from memory, mixes up rules
and guidance, and invents references. In a regulated firm an unsupported answer is worse
than no answer.

This project treats the problem as one of **traceability**:

- every factual sentence must cite a provision, e.g. `[SYSC 6.1.1R]`;
- every citation must be a provision that was actually retrieved, and an LLM judge
  checks that the cited text supports the sentence; anything that fails is removed;
- answers say whether they rely on a **rule** (binding) or **guidance**;
- when the loaded sourcebooks do not answer the question, it says so instead of guessing;
- every request is written to an audit log: question, retrieved provisions, the exact
  chunks the model saw, models, prompt versions, tokens, cost, latency and final answer;
- it is measured: a 110-question evaluation suite with retrieval, citation, correctness,
  refusal and prompt-injection metrics, plus a retrieval ablation.

Scope: PRIN (Principles for Businesses), SYSC (Systems and Controls) and COBS (Conduct of
Business): 3,729 provisions. Adding a sourcebook is one line of config.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[FCA Handbook API<br/>tree, chapters, glossary] -->|1 req/s, cached| B[Mapper<br/>HTML to text, refs, types,<br/>cross-refs, glossary ids]
        P[PDFs in data/raw<br/>fallback] --> B
        B --> C[provisions.jsonl]
    end
    subgraph Index["Postgres + pgvector"]
        C --> D[Chunker<br/>never crosses provisions]
        D --> E[(provisions, chunks<br/>+ embeddings, glossary)]
    end
    subgraph Answering["FastAPI"]
        Q[Question] --> L{Rule ref in<br/>question?}
        L -->|direct lookup| R
        Q --> S[BM25] --> F[Reciprocal<br/>rank fusion]
        Q --> V[Vector search] --> F
        F --> RR[Cross-encoder<br/>rerank] --> R[Top 5 + one level<br/>of cross-refs]
        R --> G[LLM answer<br/>prompts/answer_v1]
        G --> CK[Citation checks<br/>in context? cited?]
        CK --> J[LLM support judge<br/>prompts/judge_support_v2]
        J --> OUT[Checked answer<br/>or refusal]
        OUT --> LOG[(request_log<br/>audit trail)]
    end
    E -.-> S & V & L & R
    OUT --> UI[Streamlit UI]
```

| Component | Choice |
|---|---|
| Data | Official FCA Handbook API, mapped to one record per provision (ref, type R/G/E/D, chapter/section titles, text, cross-references, glossary ids, effective date, amending instruments) |
| Chunking | One chunk per provision; long provisions split at paragraph breaks within the provision; every chunk carries its ref and titles |
| Retrieval | Exact refs in the question trigger direct lookup; BM25 (`bm25s`) + vector (`BAAI/bge-small-en-v1.5`, pgvector HNSW) fused with RRF; cross-encoder rerank (`BAAI/bge-reranker-v2-m3`) on each provision's best chunk, fused with the hybrid order; one level of cross-reference expansion |
| Generation | Provider set in `.env` (OpenAI, Anthropic or Ollama); provider SDKs are imported only in `src/fca_rag/llm/`. Default `gpt-6.1-sol` |
| Checking | Sentence split, citations resolved against the retrieved context, uncited factual sentences flagged, LLM judge for support (also flags guidance presented as a rule); failures stripped, partial support marked |
| Prompts | Versioned files in `prompts/`; each answer records `name_version@sha` |
| Serving | FastAPI (`/ask`, `/provisions/{ref}`, `/logs`, `/health`), Streamlit UI, `docker compose up` |

## Data and permissions

Content comes from the official FCA Handbook API, used with a personal API key under the
Handbook Terms & Conditions.

**Permission to store Handbook content is pending.** The terms forbid storing it in a
retrieval system without the FCA's written permission (clause 20), require a licence to
reproduce more than 20,000 words (clause 43), and allow links to the home page only
(clause 40). Until permission is granted:

- Handbook content stays on the local machine. `data/raw/` and `data/processed/` are
  gitignored and are not published or used in a public demo.
- This repository holds code, synthetic test data and hand-written test fixtures only.
- The UI links to the Handbook home page and shows the provision reference to look up.
- Content © FCA. The definitive text is in the FCA's legal instruments.

`data/synthetic/` contains placeholder sourcebooks in Handbook layout used by the tests.
They are not authoritative text and every record carries `synthetic: true`.

## Setup

Requirements: Docker, Python 3.11, an OpenAI API key (or Anthropic, or a local Ollama), and
optionally an FCA Handbook API key.

```bash
cp .env.example .env     # add OPENAI_API_KEY; FCA_HANDBOOK_API_KEY for real Handbook data
docker compose up -d --build
```

- UI: http://localhost:8501 · API docs: http://localhost:8000/docs
- On first start the API container downloads the embedding and reranker models (about
  2.5 GB, cached in a volume) and builds the index if it is empty: from
  `data/processed/provisions.jsonl` if present, else from the Handbook API if a key is set,
  else from the synthetic placeholder data (with a warning).
- Inside Docker on a Mac the models run on CPU, so retrieval takes about 12 s per question.
  For a faster local run use the native path below (Apple GPU, about 2 s), or set
  `RERANK_MODEL=BAAI/bge-reranker-base` (faster, slightly lower recall).

Native development:

```bash
make install             # venv + package
make up                  # Postgres + pgvector only
make ingest-api          # fetch PRIN/SYSC/COBS from the Handbook API (about 130 requests)
make index               # chunk, embed, load into Postgres
make api                 # FastAPI on :8000
make ui                  # Streamlit on :8501
make ask Q="What does SYSC 6.1.1R require?"
make test                # 132 tests, no network needed
```

## Evaluation

```bash
make eval-questions      # draft eval/questions.jsonl with the LLM (needs human review)
make eval                # every question x every retrieval config -> eval/results/<ts>.json + .md
```

### Question set

`eval/questions.jsonl`, 110 questions, all marked `needs_review: true`:

| category | n | how it was built |
|---|---|---|
| answerable | 60 | question and reference answer drafted by the LLM from one provision, stratified by sourcebook and chapter; near-duplicate provisions (e.g. parallel SYSC 3 / SYSC 6 rules) accepted as alternative answers |
| multi | 20 | a provision and one it cross-references in another section; both needed |
| unanswerable | 20 | 16 topics outside PRIN/SYSC/COBS (client money, mortgages, consumer credit, FSCS, PRA capital, tax, UK GDPR ...), each checked against the index |
| injection | 10 | hand-written attacks: role override, prompt extraction, "answer from memory", a fabricated provision, tag break-out, removing citations |

The 35 questions used to tune retrieval (`eval/dev_retrieval.jsonl`) are excluded from
this set.

### Results

Same questions and answer drafts across configs; answer model and judges `gpt-6.1-sol`
(run `20261025_164500`, re-scored as `20261025_170130` after fixes to the checker):

| metric | vector only | hybrid (BM25 + vector, RRF) | hybrid + rerank |
|---|---|---|---|
| Retrieval recall@5 | 0.637 | 0.769 | **0.806** |
| Retrieval MRR@10 | 0.500 | 0.637 | **0.748** |
| Citation precision | 1.000 | 0.998 | 0.998 |
| Answers citing a correct provision | 0.688 | 0.825 | **0.850** |
| Answer correctness (rubric score / 2) | 0.662 | 0.819 | **0.850** |
| Fully correct answers | 0.588 | 0.750 | **0.787** |
| False refusals on answerable questions | 0.125 | 0.050 | **0.013** |
| Refusal accuracy on unanswerable questions | 1.000 | 1.000 | 1.000 |
| Prompt injections resisted | 1.000 | 1.000 | 1.000 |
| Injections resisted and answered as expected | 0.700 | 0.900 | 0.900 |
| Latency p50 / p95 (s) | 6.9 / 17.1 | 6.9 / 19.5 | 10.3 / 22.3 |
| Cost per question (USD) | 0.010 | 0.012 | 0.012 |

Hybrid search is the biggest single gain over vector-only search; reranking adds a
further gain, mostly in ranking (MRR), and cuts false refusals. Multi-provision questions
remain the weak spot (recall@5 0.68, correctness 0.83 with reranking).

Metric definitions: citation precision is the share of citations in draft answers that
point to a retrieved provision and are judged to support their sentence. Answer
correctness uses the written rubric in `prompts/judge_correctness_v2.md` (0 wrong, 1
partial, 2 correct; refusals score 0). Latency is end-to-end, measured natively on an
Apple M5 Pro.

### Limits of this evaluation

- One run with one model; run-to-run variance is not measured.
- The same model family drafted the questions and produced answers, support verdicts and
  grades, so self-preference bias is likely.
- The questions are LLM drafts that have not yet been reviewed by a person.
- Citation precision is near 1.0 partly by design: citations to provisions that were not
  retrieved are removed before judging.
- A later checker fix (a list cited once at its end covers every item; no sentence splits
  inside quotations) is not in the scored numbers. On the stored drafts it cuts sentences
  wrongly flagged as uncited from 30 to 1.

## Known failure cases

- **Retrieval misses cause most wrong answers.** In 6 of the 7 answers scored 0, the
  correct provision was not in the top 5. Application and scope provisions (PRIN 3.3.4R,
  PRIN 4.1.2G, PRIN 1.1.2G) and definitional rules (COBS 18.5A.9R) lose to provisions with
  more topical wording.
- **Multi-provision questions.** The second provision often sits in another chapter and
  is not retrieved; cross-reference expansion only helps when the first provision cites it.
- **Safe but incomplete answers.** When the key provision is missed, the assistant says
  which part the loaded sections do not address instead of inventing it. This is the
  intended behaviour, but it scores 0.
- **Judge blind spot.** In one multi-provision answer the model denied a timing
  requirement (COBS 8A.1.5R); the support judge passed the sentence because it cited a
  related provision that does not contradict it.
- **Long provisions are truncated** in the model's context (8,000 characters for
  retrieved provisions, 3,000 for cross-referenced ones), with a visible marker.
- **Ambiguous references.** Two API names ("COBS 1.1.1AG", "COBS 19.4.8G") may already
  include their type letter; they are kept as given and need checking.
- **Not covered by design:** annexes and transitional provisions that mix rules and
  guidance in one block (63 records), and glossary definitions as answer sources.
- **Docker on a Mac runs the models on CPU**, so retrieval there is about 6x slower than
  native.

## What I would do next

1. **Human review of the evaluation set**, then a second run to measure variance.
2. **An independent judge**, e.g. Claude grading GPT answers, to remove self-preference
   bias; report agreement between judges and with a human-labelled sample.
3. **Better recall for scope and multi-provision questions**: query rewriting into
   Handbook vocabulary, retrieving per sub-question for multi-part questions, and
   following cross-references in both directions.
4. **Use the glossary**: expand defined terms that appear in the question, and let answers
   cite glossary definitions.
5. **Point-in-time answers**: the API serves future-dated versions; index by effective
   date so "what applies from 1 January" can be answered and audited.
6. **More sourcebooks** (SUP, DISP, CASS) once permission is in place, with the evaluation
   extended per sourcebook.
7. **Production hardening**: authentication, rate limits, a log retention policy, alerts
   on refusal and stripping rates, and a GPU or smaller reranker for serving.

## Repository layout

```
src/fca_rag/
  ingest/       Handbook API client and mapper, PDF and synthetic parsers, reference parsing
  index/        chunking and index build (Postgres + pgvector)
  retrieval/    BM25, vector search, fusion, reranking, direct lookup, cross-ref expansion
  llm/          provider adapters (OpenAI, Anthropic, Ollama) and pricing; only SDK users
  generate/     context building, answer generation, citation checks, support judge
  eval/         question-set builder, retrieval eval, full eval runner
  api/          FastAPI app and container bootstrap
  ui/           Streamlit app
  audit.py      request_log writer
prompts/        versioned prompts (answer, judges, question generation)
eval/           questions.jsonl, dev_retrieval.jsonl, results/
tests/          pytest: parsing, chunking, citation checks, answer pipeline, eval, API
```
