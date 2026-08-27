# JARVIS

A lightweight, modular personal AI assistant. **Phase 1** delivers a conversational assistant with
a text chat UI and a foundation ready for voice input/output in the next phase.

**Voice input**: push-to-talk via the browser's built-in Web Speech API (Chrome/Edge recommended) —
the mic button transcribes speech into the normal message box and sends it through the exact same
chat pipeline as typed text. No wake word, no background recording; mic access is requested only
when you click the button. Browsers without speech recognition simply hide the button.

**Voice output**: assistant replies are spoken aloud via the browser's speech synthesis (toggle in
the header, preference persisted). A Stop control appears while speaking; starting a new message
always silences the previous one. The TTS engine sits behind a small interface
(`frontend/src/lib/tts.ts`) so a local or higher-quality engine can replace it later. Text
responses are always shown regardless of voice output state.

## Architecture

```
Frontend (React + TS + Vite)
        │  HTTP JSON  (WebSocket-ready design)
        ▼
Backend API (FastAPI)
        ▼
Agent Core            ← orchestration: prompt assembly, history trimming
        ▼
Model Router          ← picks provider + model (request override > env > config/models.json)
        ▼
AI Provider           ← pluggable adapter (OpenRouter today; local/other cloud later)
```

The frontend never talks to OpenRouter directly — the API key lives only inside the backend.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for layer details and extension points.

## Folder structure

```
JARVIS/
├── frontend/                  # React + TypeScript + Vite chat interface
│   └── src/
│       ├── components/        # MessageList, ChatInput
│       ├── lib/api.ts         # Backend HTTP client
│       ├── types/chat.ts      # Wire types (mirror of shared schema)
│       ├── App.tsx            # Chat state + layout
│       └── index.css          # Dark theme styles
├── backend/
│   ├── app/
│   │   ├── api/routes/        # /health, /chat, /conversations route handlers
│   │   ├── agent/             # AgentCore + ModelRouter
│   │   ├── conversations/     # ConversationManager (session store, context windowing)
│   │   ├── providers/         # AIProvider base, OpenRouter adapter, factory
│   │   ├── models/schemas.py  # Pydantic request/response models
│   │   ├── core/config.py     # Typed settings from .env
│   │   └── main.py            # FastAPI app factory, CORS, lifespan
│   ├── requirements.txt
│   └── .venv/                 # created during install (git-ignored)
├── shared/schemas/            # Language-neutral API contract (JSON Schema)
├── config/models.json         # Default model + curated model catalog
├── docs/ARCHITECTURE.md
├── .env.example               # Backend env template
└── README.md
```

## Prerequisites

- Node.js 18+ (tested on 24.x)
- Python 3.11+ (tested on 3.14.x)
- An [OpenRouter](https://openrouter.ai) API key

## Installation

```powershell
# backend
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# configuration (project root)
copy .env.example .env    # then set OPENROUTER_API_KEY (and optionally OPENROUTER_MODEL)

# frontend
cd ..\frontend
npm install
```

## Development commands

| Command | Where | Purpose |
| --- | --- | --- |
| `.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000` | `backend/` | Run API with hot reload |
| `npm run dev` | `frontend/` | Run chat UI at http://localhost:5173 |
| `npm run typecheck` | `frontend/` | Strict TypeScript check |
| `npm run build` | `frontend/` | Typecheck + production bundle (`dist/`) |
| `npm run preview` | `frontend/` | Serve the production build |

Interactive API docs: http://localhost:8000/docs

## Environment variables

Backend reads a `.env` file at the project root (template: `.env.example`). Real environment
variables take precedence.

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OPENROUTER_API_KEY` | for chat | — | OpenRouter secret key. Never sent to the frontend. |
| `OPENROUTER_MODEL` | no | `config/models.json` default | Model id used for every request |
| `AI_PROVIDER` | no | `openrouter` | Provider switch for the Model Router |
| `OPENROUTER_BASE_URL` | no | `https://openrouter.ai/api/v1` | Upstream endpoint |
| `SYSTEM_PROMPT` | no | JARVIS persona | Prepended as the system message |
| `CORS_ORIGINS` | no | localhost:5173 pair | Comma-separated allowed origins |
| `REQUEST_TIMEOUT_SECONDS` | no | `60` | Upstream call timeout |
| `MAX_CONTEXT_MESSAGES` | no | `40` | Max conversation turns sent to the model |
| `MAX_CONTEXT_CHARACTERS` | no | `24000` | Character budget for model context (oldest turns dropped, never summarized) |
| `MAX_STORED_CONVERSATIONS` | no | `100` | Session store capacity (LRU eviction) |
| `MAX_STORED_MESSAGES_PER_CONVERSATION` | no | `200` | Stored turns per session |

Frontend (optional `frontend/.env`, template: `frontend/.env.example`):

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Backend base URL |

## How frontend and backend communicate

- Plain HTTP + JSON. Conversations are **session-based**: the backend owns message history in
  memory per `conversation_id`.
- The client sends `POST /api/v1/chat`:
  `{ "message": "...", "conversation_id": null }` — omit/null id starts a new session.
- The backend replies with `ChatResponse`:
  `{ "reply": "...", "model": "...", "provider": "openrouter", "conversation_id": "...", "created_at": "ISO-8601" }`
  — the client echoes `conversation_id` back on every following message.
- "New Chat" calls `POST /api/v1/conversations/{id}/clear` and resets local state; a cleared
  session keeps no memory of prior turns.
- Errors use FastAPI's envelope: `{ "detail": "human readable reason" }`
  (422 validation · 502 upstream/provider failure · 503 provider not configured).
- The UI pings `GET /api/v1/health` on load to show the online/offline indicator.
- CORS is enabled by the backend for the local dev origin only.
- The canonical contract is `shared/schemas/chat.schema.json`; it is mirrored by
  `backend/app/models/schemas.py` and `frontend/src/types/chat.ts`.

The backend is structured so WebSocket streaming can be added later without touching Agent Core
(see docs/ARCHITECTURE.md → Extension points).

## Roadmap

- Phase 2: voice input/output (mic capture, STT/TTS) on top of this foundation
- Later: browser automation, device control, vision — plugged into Agent Core as capability modules
