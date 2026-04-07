# Chatbot

A local-first RAG chatbot that answers questions from preloaded documents and live tool calls. Runs entirely on your machine with no cloud API required.

## What it does

- Answers questions about loaded documents (PDF, Markdown, TXT) with source citations
- Calls mock tools for live data: vacation balance, manager, team, public holidays
- Manages files in a sandboxed workspace (list, read, create, rename, move)
- Routes each question to documents, tools, or both using deterministic keyword rules
- All AI runs locally via [Ollama](https://ollama.com)

## Architecture

```
POST /api/chat
    → Intent Router      retrieval / tool / hybrid
    → Retriever          embed question → cosine similarity search over chunks
    → Tool Layer         HR tools, file tools (sandboxed)
    → LLM (Ollama)       grounded answer generation
    → ChatResponse       answer + source citations + intent
```

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) installed and running

## Setup

```bash
cd backend

python3 -m venv .venv
source .venv/bin/activate      # Mac/Linux
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt

ollama pull llama3.2
ollama pull nomic-embed-text

cp .env.example .env

uvicorn main:app --reload --port 8000
```

Open `http://localhost:8000/app` to use the chat UI.

## Running tests

```bash
cd backend
source .venv/bin/activate
python -m pytest tests/ -v
```

All tests mock Ollama — no live server needed to run the test suite.

## Preloaded documents

Drop any `.pdf`, `.md`, or `.txt` file into `backend/data/` and restart the server.

| File | Content |
|---|---|
| `employee-handbook.md` | Vacation, notice, remote work, and conduct policies |
| `research-summary.txt` | Sleep and cognitive performance research summary |
| `your-document.pdf` | Add your own PDF — page-level chunking and citation included |

## Demo questions

**Documents**
- "What is the vacation policy?"
- "How many notice days do I need to resign?"
- "What are the key findings of the research?"

**Tools**
- "How many vacation days do I have left?"
- "Who is my manager?"
- "Who is on my team?"
- "What public holidays are coming up?"
- "List files"
- "Read file notes.txt"
- "Create a file called ideas.txt with content Hello world"
- "Rename notes.txt to meeting-notes.txt"

**Hybrid**
- "According to the handbook, how many notice days do I need — and how many vacation days do I have left?"

## Project structure

```
chatbot/
├── backend/
│   ├── src/
│   │   ├── ingestion/   file loader, parsers (PDF/MD/TXT), chunker, pipeline
│   │   ├── retrieval/   embedder, vector index, retriever
│   │   ├── router/      deterministic intent router
│   │   ├── tools/       tool interface, HR tools, file tools, registry
│   │   └── chat/        LLM service, orchestrator
│   ├── tests/           unit tests (Ollama mocked throughout)
│   ├── data/            preloaded documents — indexed at startup
│   ├── mock-data/       employees.json, holidays.json
│   ├── workspace/       sandboxed directory for file tools
│   └── main.py          FastAPI app entry point
└── frontend/
    └── index.html       single-page chat UI
```

## Design decisions

**Deterministic routing over agentic routing** — small local models are unreliable at routing decisions. Regex keyword rules are brittle for edge cases but predictable and debuggable in a demo context.

**In-memory vector index** — numpy cosine similarity over a flat matrix. Fast enough for small document sets with zero infrastructure overhead. A production system would use pgvector or a dedicated vector store.

**Sandboxed file tools** — every path is validated against the workspace root after symlink resolution. `..` traversal is rejected before any filesystem access.

**Chunking with overlap** — 600-word windows with 100-word overlap so sentences near chunk boundaries appear in full in at least one chunk.

**Mocked services** — HR tools and file tools use local JSON and the filesystem. Swapping in real API calls is a one-file change per tool; the interface and routing are unchanged.

## What I would improve with more time

- **Streaming responses** — stream tokens from Ollama for faster perceived latency
- **Persistent index** — persist embeddings to disk to avoid re-indexing on every restart
- **LLM-based routing fallback** — use the generation model for questions that don't match any keyword pattern
- **Reranking** — cross-encoder reranking step after initial retrieval for better chunk selection
- **Conversation history** — pass recent turns to the LLM so follow-up questions resolve correctly
- **Real integrations** — replace mock HR JSON with real API calls (BambooHR, Google Calendar, etc.)
- **Evaluation harness** — small set of question/answer pairs to score retrieval and generation quality automatically
