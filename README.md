# MedGuide: A Retrieval-Grounded Medical Chatbot for Text, Voice and Image Queries

MedGuide is a web-based medical **education and triage assistant**. Users ask questions by typing, speaking, or uploading/capturing an image. The system finds relevant passages in a medical encyclopedia (stored in a vector database), searches the web when that is not enough, and asks a large language model to write a cautious, cited answer. Answers can be read aloud.

> **Medical disclaimer:** MedGuide is for educational purposes only. It is not a doctor, does not diagnose, and does not prescribe medication. For emergencies (severe chest pain, stroke symptoms, severe bleeding, difficulty breathing, unconsciousness, suicidal thoughts) contact emergency services immediately.

---

## Table of contents

1. [Features](#1-features)
2. [Architecture](#2-architecture)
3. [How a question is answered (step by step)](#3-how-a-question-is-answered-step-by-step)
4. [Technology stack](#4-technology-stack)
5. [Project structure](#5-project-structure)
6. [Setup and installation](#6-setup-and-installation)
7. [Configuration (`.env`)](#7-configuration-env)
8. [Ingesting the knowledge base](#8-ingesting-the-knowledge-base)
9. [Running the app](#9-running-the-app)
10. [API reference](#10-api-reference)
11. [Safety design](#11-safety-design)
12. [Troubleshooting](#12-troubleshooting)
13. [Known limitations and future work](#13-known-limitations-and-future-work)

---

## 1. Features

- **Text chat** with short conversation history.
- **Voice input**: record from the microphone; speech is transcribed with Groq Whisper and placed in the message box.
- **Voice output ("Read answer")**: answers are read aloud with Groq Orpheus text-to-speech, with an automatic fallback to the browser's built-in voice.
- **Image input**: upload a PNG/JPEG/WebP (max 5 MB) or capture from the camera. A vision model describes what is visibly present (no diagnosis).
- **Retrieval-Augmented Generation (RAG)**: answers are grounded in passages from *The Gale Encyclopedia of Medicine* stored in Pinecone.
- **Web search fallback** with Tavily for current guidelines or when the knowledge base has weak matches.
- **Citations**: every answer lists PDF page numbers and/or web URLs.
- **Conversation memory** through a LangGraph SQLite checkpointer.
- **Optional API token** protection and CORS restrictions.

## 2. Architecture

![Architecture diagram](Architeture.png)

> The diagram is a high-level illustration. Where it differs from the code, this README and the code are authoritative (see the note after the component table).

The system has four layers:

| Layer | What it is | Files |
|---|---|---|
| **Frontend** | Single page (HTML/CSS/JS): chat, mic, camera, image upload, read-aloud | `templates/index.html`, `static/app.js`, `static/style.css` |
| **Backend** | FastAPI app exposing chat, transcription, speech and health endpoints; validates input; calls Groq | `app/main.py`, `app/config.py` |
| **Agent** | LangGraph workflow: retrieve → route → (web search) → answer | `app/agent.py` |
| **Knowledge** | Embeddings + Pinecone vector search; one-time PDF ingestion | `app/knowledge.py`, `ingest.py` |

External services:

| Service | Purpose |
|---|---|
| **Groq** | Chat LLM, vision model, Whisper speech-to-text, Orpheus text-to-speech |
| **Pinecone** | Vector database holding the encyclopedia chunks |
| **Tavily** | Web search for current/missing information |
| **Hugging Face (local model)** | `all-MiniLM-L6-v2` sentence embeddings (runs on your machine) |

**Differences from the diagram (code is the truth):**

- Real endpoints are `GET /`, `GET /api/health`, `POST /api/chat`, `POST /api/transcribe`, `POST /api/speak`. There are no `/chat-voice`, `/chat-image` or `/upload` endpoints. Images are sent inside `/api/chat`; voice is *transcribe, then chat*.
- There is no separate "Understand Query" node. The graph is `retrieve → route → web (optional) → answer`, and routing is rule-based (keywords or a low similarity score).
- Image analysis runs *before* the graph; its text description is passed in as input.
- The PDF has **637 pages** (the diagram says 537).

## 3. How a question is answered (step by step)

1. **User input** – The user types, records voice, or attaches an image in the browser.
2. **Voice (optional)** – The recording is posted to `/api/transcribe`; Groq Whisper returns text that fills the message box.
3. **Chat request** – The browser posts `{message, history, image_data}` to `/api/chat`.
4. **Validation** – The backend checks the token (if configured), message length (≤ 4000), history size, and image type/size.
5. **Image description (optional)** – A Groq vision model describes only visible features, explicitly without diagnosing.
6. **Retrieve** – The question (plus the image description) is embedded locally and the top 3 similar chunks are fetched from Pinecone (minimum similarity 0.30).
7. **Route** – The agent goes to **web search** if the question contains words such as *latest, current, 2026, guideline, updated, new treatment*, or if there are no PDF hits, or the best score is below **0.62**. Otherwise it answers from the PDF alone.
8. **Web search (conditional)** – Tavily returns up to 4 results (title, URL, snippet).
9. **Answer** – The Groq chat model receives the safety system prompt, recent history, the question, the image description, PDF excerpts and web results, and writes the answer.
10. **Response** – The API returns `answer`, `sources` (PDF pages / URLs), `tools` used and a `conversation_id`. The browser shows them.
11. **Read aloud (optional)** – The answer is cleaned (markdown, citations, URLs removed), split into ≤ 200-character sentences, and sent to `/api/speak`. If Groq TTS is unavailable, the browser's own voice is used.

## 4. Technology stack

- **Python 3.12**, **FastAPI**, **Uvicorn**, Pydantic / pydantic-settings
- **LangGraph** (+ `langgraph-checkpoint-sqlite`) and **LangChain-Groq**
- **Groq** models: `openai/gpt-oss-20b` (chat), `qwen/qwen3.8-27b` (vision), `whisper-large-v3` (STT), `canopylabs/orpheus-v1-english` (TTS)
- **Pinecone** (serverless, cosine, 384 dimensions)
- **sentence-transformers** `all-MiniLM-L6-v2`
- **Tavily** web search
- **PyMuPDF** for PDF text extraction, **LangChain Text Splitters** for chunking
- Plain **HTML / CSS / JavaScript** frontend (MediaRecorder, getUserMedia, Web Speech API)

## 5. Project structure

```
medical_chatbot/
├── app/
│   ├── main.py        # FastAPI app: endpoints, validation, vision, STT, TTS
│   ├── agent.py       # LangGraph workflow and safety system prompt
│   ├── knowledge.py   # Embeddings, Pinecone index creation and search
│   └── config.py      # Settings loaded from .env
├── data/
│   └── Medical_book.pdf   # Gale Encyclopedia of Medicine (source document)
├── static/
│   ├── app.js         # Frontend logic (chat, mic, camera, read-aloud)
│   └── style.css      # Styling
├── templates/
│   └── index.html     # Single-page UI
├── ingest.py          # One-time PDF -> chunks -> embeddings -> Pinecone
├── test.py            # Quick manual test of the agent graph
├── requirements.txt   # Python dependencies
├── medical_memory.db  # SQLite conversation memory (created automatically)
├── Architeture.png    # Architecture diagram
├── notepoints         # Developer notes
└── .env               # Secrets and settings (never commit)
```

### What each file does

- **`app/main.py`** – Creates the FastAPI app with CORS and static files. Defines request models, token authentication, image validation + Groq vision description (`inspect_image`), and the five routes. Blocking SDK calls for transcription run in a thread pool.
- **`app/agent.py`** – Holds the `SYSTEM` safety prompt and the LangGraph state (`question, history, image_description, kb, web, answer, route`). Nodes: `retrieve`, `route`, `web_search`, `answer`. Conversation state is persisted in `medical_memory.db`.
- **`app/knowledge.py`** – Lazily creates Groq/Pinecone clients and the embedding model, creates the Pinecone index if missing, embeds text, and runs `search_kb`.
- **`app/config.py`** – `Settings` class; also points SSL to `certifi` if no valid certificate path is set.
- **`ingest.py`** – Reads the PDF, groups text under encyclopedia headings (Definition, Description, Risks, …), chunks with `RecursiveCharacterTextSplitter` (1800 chars, 250 overlap), embeds, and upserts to Pinecone with metadata (text, page, section, source). Vector IDs are SHA-256 hashes, so re-running does not create duplicates.
- **`static/app.js`** – Chat submission, history, status check, image upload/camera capture, microphone recording and transcription, and chunked read-aloud with browser-voice fallback.

## 6. Setup and installation

**Prerequisites:** Python 3.12, a Groq API key, a Pinecone API key, (optional) a Tavily API key.

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate          # Windows
# source venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt
```

The first run downloads the embedding model (~90 MB) and can take a minute.

## 7. Configuration (`.env`)

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_key
PINECONE_API_KEY=your_pinecone_key
TAVILY_API_KEY=your_tavily_key          # optional; web search is skipped without it
PINECONE_INDEX=medical-agent-demo

GROQ_CHAT_MODEL=openai/gpt-oss-20b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
GROQ_STT_MODEL=whisper-large-v3
GROQ_TTS_MODEL=canopylabs/orpheus-v1-english
GROQ_TTS_VOICE=troy
EMBEDDING_MODEL=all-MiniLM-L6-v2

API_TOKEN=choose_a_secret              # optional; if set, requests need "Authorization: Bearer <token>"
ALLOWED_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
```

**Never commit `.env` or share your keys.** If a key is ever exposed, rotate it in the provider's dashboard.

> **Groq text-to-speech:** the Orpheus model requires your Groq organisation admin to accept its terms once at
> `https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english`. Until then, "Read answer" uses the browser's voice.

If `API_TOKEN` is set, paste it into the "API access" box on the page.

## 8. Ingesting the knowledge base

Run once (or whenever the PDF changes):

```powershell
python ingest.py --pdf data/Medical_book.pdf
```

This extracts sections, creates chunks, embeds them, creates the Pinecone index if needed (384 dimensions, cosine), and uploads in batches of 50. The embedding model and the index dimension **must match** (MiniLM = 384).

## 9. Running the app

```powershell
uvicorn app.main:app --port 8000
```

Open **http://localhost:8000**. The status badge shows "● Connected" when the API keys are configured. Camera and microphone require `localhost` or HTTPS.

To test the agent without the web UI: `python test.py`.

## 10. API reference

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/` | – | The web page |
| GET | `/api/health` | – | Status, which keys are configured, model names |
| POST | `/api/chat` | JSON `{message, history[], image_data?}` (+ optional header `X-Conversation-ID`) | `{answer, sources[], tools[], conversation_id}` |
| POST | `/api/transcribe` | multipart `file` (webm, wav, mp3, mp4, m4a, ogg, flac; ≤ 25 MB) | `{text}` |
| POST | `/api/speak` | JSON `{text}` (≤ 200 chars) | `audio/wav` |

Errors use standard HTTP codes: 400 invalid input, 401 bad token, 413 file too large, 422 validation error, 502 upstream (Groq/Pinecone) failure, 503 missing API keys.

## 11. Safety design

- The system prompt forbids definitive diagnoses, prescriptions and dosages, requires uncertainty and "when to see a clinician" guidance, and directs emergencies to emergency services.
- Retrieved text is treated as data and cannot override the instructions.
- The source book is dated (2002, partial coverage) and the model is told to label it historical and prefer current guidance for time-sensitive topics.
- The vision step describes only what is visible and never claims absence of disease.
- Input limits, image/audio type checks, optional bearer token, and a restricted CORS policy reduce abuse.

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Status shows "Configure API keys" | `GROQ_API_KEY` or `PINECONE_API_KEY` missing in `.env` |
| 502 "AI service failed" | Check the server console: bad key, missing Pinecone index (run `ingest.py`), or no internet |
| Read answer is silent / "terms not accepted" | Accept the Orpheus terms in the Groq console (see section 7); the browser voice is used meanwhile |
| Mic/camera does nothing | Use `http://localhost` or HTTPS and allow browser permissions |
| "Unsupported audio format" | Fixed in current code (codec suffix is ignored); restart the server |
| Old behaviour after code change | Hard-refresh the page (Ctrl+F5) and restart Uvicorn |
| Slow first request | The embedding model loads on first use |

## 13. Known limitations and future work

- The knowledge base is one 2002 encyclopedia covering only part of the alphabet; answers on newer topics rely on web search.
- Routing is keyword/score based, not LLM-based.
- The frontend does not yet send `X-Conversation-ID`, so each message starts a new memory thread (only the last 8 messages of history are sent).
- Text-to-speech reads only a cleaned version of the answer in ≤ 200-character pieces.
- Ideas: add `conversation_id` handling in the UI, streaming responses, re-ranking of retrieved chunks, more medical sources, automated tests, and Docker packaging.
