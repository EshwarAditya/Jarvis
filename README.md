# JARVIS / TITAN — Personal AI Assistant

A voice-first, privacy-conscious personal AI assistant built with **FastAPI (Python)** and **React + TypeScript (Vite)**, featuring universal desktop computer-use, screen vision, persistent semantic memory, task/mission tracking, and an offline client-side privacy firewall targeting **SIH26171** (*"On-device Visual Perception for Light-weight Browser Agents"*).

> See **[FEATURES.md](FEATURES.md)** for the earlier detailed feature catalog, natural-language commands, API reference, and platform notes.

## Highlights

- **Dual-Mode Interface**:
  - **Orb Mode**: Animated holographic energy orb visualizing assistant state (`idle`, `listening`, `thinking`, `speaking`, `error`), with hands-free wake-word activation (**"Hey/Hi/OK/Yo TITAN"** or **"JARVIS"**), voice **barge-in/interruption** (`4.0s` follow-up grace window), quick prompts, and live transcript.
  - **Chat Mode**: Clean Markdown chat view with headings, lists, links, fenced code blocks with one-click copy, auto-scroll, and backend health status.
- **Voice Input & Output**: Always-ready Web Speech API recognition (Chrome/Edge recommended) plus browser `SpeechSynthesis` TTS that strips Markdown/code blocks before speaking (persisted header toggle + Stop button).
- **Visual Lens (Camera)**: Toggleable webcam panel to capture a frame in-memory and analyze it via `POST /api/v1/vision/analyze`.
- **38 Registered Tools**:
  - **Desktop, Window & System**: App launching (incl. VS Code, Office, Spotify, Discord, WhatsApp, Telegram, Slack, Zoom, Teams, Notion, VLC, OBS, Steam, Brave, Opera + App Paths lookup), window list/focus/graceful close (with self-protection), `window_control` (minimize/maximize/restore/`show_desktop`), `desktop_status`, `volume_control` (CoreAudio + Win32 media-key fallback), `media_control` (play/pause/next/prev/stop), `brightness_control`, `device_discovery`, `system_info` (OS, CPU, battery %, screen size, active window), `clipboard` (read redacted / write).
  - **Files & Folders**: `open_folder`, `list_files`, `open_file`, `read_text_file` (secret-redacted), `write_text_file` (asks confirmation on overwrite), `search_files`.
  - **Browser & Chrome Screen Reader**: `browser_control` (Antigravity-style `new_tab`, `open_url`, `close_tab`, `reopen_tab`, `next_tab`, `prev_tab`, `switch_tab` 1–9, `list_tabs` with CDP + Win32 fallback, `focus_browser`), `read_browser_screen` (Gemini-style browser capture, question answering, and 2–3 actionable next-step suggestions), `open_url`, `search_web`, `fetch_web_page` (SSRF-safe).
  - **UiPath-Style RPA Workflows**: `automation_workflow` (SQLite-backed `save`, `list`, `delete`, `run` with per-step retries, delays, `stop_on_error`, `dry_run`, and execution trace).
  - **Input, Vision & Utilities**: Mouse & keyboard input (including full modifier hotkeys via `HOTKEY_KEYS_VK`), `take_screenshot` (true Win32 foreground window & real bounds), `analyze_screen`, `locate_element`, `click_element`, `verify_action`, `calculator`, `current_time`.
- **Memory, Workflows & Missions**: SQLite-backed semantic memory (`memory.db`) with deduplication and secret blocking, bounded task history (`task_history.db`, max 100 records), saved workflow patterns, persistent multi-session missions, and ephemeral multi-turn `TaskState`.
- **Safety & Confirmations**: Allowlists, rate-limited input, dynamic HIGH-risk action confirmation (120s expiring `yes`/`no` gate, incl. file overwrite), sensitive-query blocking, and secret redaction across vision, clipboard, file reads, memory, and logs.
- **On-Device Privacy Firewall (SIH26171 Phase 1)**: Zero-network client-side module (`frontend/src/lib/privacy/`) for PII/secret detection, Luhn-checked payment card detection, anonymized token replacement, and HTML5 Canvas blackout redaction. See [docs/PRIVACY_ARCHITECTURE.md](docs/PRIVACY_ARCHITECTURE.md).
- **Resilient Free-Model Routing**: OpenRouter provider with ordered fallback models for both chat and multimodal vision (`OPENROUTER_VISION_MODEL` + `OPENROUTER_FALLBACK_MODELS`), retry handling, daily free-quota detection, and timeout bounds.

## Architecture

```
Frontend (React + TS + Vite)
  ├── Orb Mode / Chat Mode / Visual Lens (Camera)
  ├── Voice Pipeline ("Hey TITAN" wake word, barge-in, TTS)
  └── Local Privacy Firewall (offline detection & Canvas redaction)
        │  HTTP JSON  (WebSocket-ready design)
        ▼
Backend API (FastAPI — /api/v1/*)
        ▼
AgentCore             ← intent resolution, confirmations, memory injection, bounded tool loop
  ├── ConversationManager  ← in-memory sessions, ShortTermContext, TaskState
  ├── MemoryManager        ← SQLite semantic memory, workflows, missions + TaskHistoryManager
  ├── ConfirmationManager  ← 120s expiring HIGH-risk action gate
  ├── ToolManager          ← schema validation, dynamic risk checks, 38 registered tools
  ├── VisionManager        ← OpenRouter multimodal vision + 15s observation cache
  └── ModelRouter          ← provider & model precedence + fallback routing
        ▼
AI Provider           ← pluggable adapter (OpenRouter today; local/other cloud later)
```

The frontend never talks to OpenRouter directly — the API key lives only inside the backend.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/PRIVACY_ARCHITECTURE.md](docs/PRIVACY_ARCHITECTURE.md) for architectural details.

## Folder structure

```
Jarvis/
├── frontend/
│   ├── src/
│   │   ├── components/         # TitanOrb, AssistantStatusChip, CameraPanel, ChatInput,
│   │   │                       # MessageList, MarkdownContent, ErrorBanner, icons
│   │   ├── hooks/              # useVoiceInput, useSpeechRecognition, useSpeechOutput, useCamera
│   │   ├── lib/
│   │   │   ├── api.ts          # Backend HTTP client (/chat, /vision/analyze, /clear, /health)
│   │   │   ├── tts.ts          # Swappable browser TTS engine
│   │   │   └── privacy/        # SIH26171 Phase 1 offline privacy firewall + tests (A–O)
│   │   ├── types/              # chat.ts, speech.d.ts
│   │   ├── App.tsx             # Dual-mode Orb/Chat app state + layout
│   │   └── index.css           # Futuristic dark theme styles
│   ├── browser-extension/      # MV3 DOM perception TypeScript contracts
│   ├── .env.example
│   └── package.json
├── backend/
│   ├── app/
│   │   ├── api/routes/         # /health, /chat, /conversations, /memory, /memories, /vision
│   │   ├── agent/              # AgentCore, context-aware intent resolver, ModelRouter
│   │   ├── conversations/      # ConversationManager, ShortTermContext, TaskState, WorkspaceSnapshot
│   │   ├── memory/             # MemoryManager, TaskHistoryManager, WorkflowPatternManager, PersistentMissionManager
│   │   ├── providers/          # AIProvider base, factory, OpenRouterProvider (with fallback)
│   │   ├── vision/             # VisionProvider, VisionManager, OpenRouterVisionProvider, locate.py
│   │   ├── tools/              # 26 tools + ToolRegistry, ToolManager, safety.py, confirmation.py, input_controller.py
│   │   ├── models/schemas.py   # Pydantic request/response models
│   │   ├── core/config.py      # Typed settings loaded from root .env
│   │   ├── tests/              # Automated & real-runtime validation scripts
│   │   └── main.py             # FastAPI app factory, CORS, lifespan & tool registration
│   └── requirements.txt
├── shared/schemas/             # Language-neutral API contract (chat.schema.json)
├── config/models.json          # Default model + curated model catalog
├── docs/
│   ├── ARCHITECTURE.md
│   └── PRIVACY_ARCHITECTURE.md
├── FEATURES.md                 # Full feature list, 26 tools, commands & API reference
├── idea.md                     # Original long-term vision notes
├── .env.example                # Backend environment template
└── README.md
```

## Prerequisites

- **Node.js 18+** (privacy tests use `node --experimental-strip-types`)
- **Python 3.11+**
- An [OpenRouter](https://openrouter.ai) API key
- **Windows** recommended for full native desktop automation; Chromium browser (Chrome/Edge) recommended for continuous voice recognition

## Installation

```powershell
# backend
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# optional native Windows extras (volume, brightness, device discovery, Pillow screenshot capture)
# .\.venv\Scripts\python.exe -m pip install pycaw comtypes wmi pillow

# configuration (project root)
cd ..
copy .env.example .env    # then set OPENROUTER_API_KEY (and optionally OPENROUTER_MODEL)

# frontend
cd frontend
npm install
```

## Development & Test Commands

| Command | Where | Purpose |
| --- | --- | --- |
| `.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000` | `backend/` | Run API with hot reload |
| `npm run dev` | `frontend/` | Run UI at `http://localhost:5173` |
| `npm run typecheck` | `frontend/` | Strict TypeScript check |
| `npm run build` | `frontend/` | Typecheck + production bundle (`dist/`) |
| `npm run preview` | `frontend/` | Serve production build |
| `npm test` | `frontend/` | Run SIH26171 Phase 1 privacy firewall test suites (A–O) |

Interactive API docs: `http://localhost:8000/docs`

## Environment variables

Backend reads `.env` at the project root (template: `.env.example`). Real environment variables take precedence.

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OPENROUTER_API_KEY` | for chat/vision | — | OpenRouter secret key. Never sent to the frontend. |
| `OPENROUTER_MODEL` | no | `openrouter/free` (falls back to `config/models.json`) | Primary chat model id |
| `OPENROUTER_VISION_MODEL` | no | `dots-studio/dots-3-note-preview:free` | Multimodal model id for screen/camera analysis |
| `OPENROUTER_FALLBACK_MODELS` | no | `""` | Comma-separated fallback models tried on retryable errors |
| `OPENROUTER_MAX_MODEL_ATTEMPTS` | no | `3` | Max model attempts per request |
| `AI_PROVIDER` | no | `openrouter` | Provider switch for the Model Router |
| `OPENROUTER_BASE_URL` | no | `https://openrouter.ai/api/v1` | Upstream endpoint |
| `SYSTEM_PROMPT` | no | TITAN persona | Prepended as the system instruction |
| `CORS_ORIGINS` | no | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed origins |
| `REQUEST_TIMEOUT_SECONDS` | no | `60` | Upstream call timeout (overall capped at 35s) |
| `MAX_HISTORY_MESSAGES` | no | `20` | Legacy history cap setting |
| `MAX_CONTEXT_MESSAGES` | no | `40` | Max conversation turns sent to the model |
| `MAX_CONTEXT_CHARACTERS` | no | `24000` | Character budget for model context |
| `MAX_STORED_CONVERSATIONS` | no | `100` | In-memory session store capacity (LRU eviction) |
| `MAX_STORED_MESSAGES_PER_CONVERSATION` | no | `200` | Stored turns per session |
| `MAX_TOOL_CALLS_PER_REQUEST` | no | `5` | Max tool executions per turn (max 3 loop iterations) |
| `CONFIRMATION_EXPIRES_SECONDS` | no | `120` | TTL for pending HIGH-risk action confirmations |

Frontend (optional `frontend/.env`, template: `frontend/.env.example`):

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Backend base URL |

## API Overview

- `GET /api/v1/health` — Backend health and default model check
- `POST /api/v1/chat` — Conversational AI + tool orchestration (`message`, optional `conversation_id`, optional `model`)
- `POST /api/v1/conversations/{conversation_id}/clear` — Reset in-memory session context
- `POST /api/v1/memory`, `GET /api/v1/memories`, `GET /api/v1/memories/search`, `GET/PUT/DELETE /api/v1/memory/{id}`, `DELETE /api/v1/memories` — Persistent semantic memory CRUD & search
- `POST /api/v1/vision/analyze` — Base64 screenshot/camera frame analysis

Errors use FastAPI's `{ "detail": "..." }` envelope (`422` validation · `429` rate limit · `502` upstream failure · `503` provider not configured · `504` timeout). Local SQLite databases (`backend/app/memory/*.db`) and `.env` are git-ignored so personal data and secrets are never committed.

## Roadmap (SIH26171)

- **Next**: MV3 browser extension content scripts for live DOM/form bounding-box perception
- **Next**: Local OCR (WebAssembly/Tesseract) and on-device vision inference (ONNX Runtime Web / WebGPU)
- **Next**: Sanitized payload protocol connecting the privacy firewall to `AgentCore` + in-browser DOM execution
- **Later**: Streaming / WebSocket responses (`/api/v1/ws`) and additional LLM providers (Ollama, llama.cpp, etc.)

See [FEATURES.md](FEATURES.md#12-implemented-vs-planned-roadmap) for the full implemented vs. planned breakdown.
