# TITAN Architecture

## Layers

```
Frontend (React + TS + Vite)
        │  HTTP JSON  (WebSocket-ready design)
        ▼
Backend API (FastAPI)
        ▼
Agent Core            ← orchestration: prompt assembly, response shaping
     │        ▼
     │   Model Router          ← picks provider + model (request override > env > config/models.json)
     │        ▼
     │   AI Provider           ← pluggable adapter (OpenRouter today, local/cloud later)
     ▼
ConversationManager   ← in-memory sessions: ordering, context windowing, clearing
```

The frontend never talks to OpenRouter directly. The API key exists only inside the backend process.

## Conversation management

- The server owns conversation state per `conversation_id` (session-based, in-memory; no database).
- The system instruction is stored in Settings and injected at context-build time — never part of
  the stored message list.
- Per turn: the user message is appended **before** inference; the assistant reply is appended
  **only after** a successful inference. If inference fails, the unanswered user message is rolled
  back so retries never duplicate turns.
- Context sent to the model = system instruction + most recent messages within
  `MAX_CONTEXT_MESSAGES` / `MAX_CONTEXT_CHARACTERS`. Oldest turns are dropped as-is — summaries are
  never fabricated.
- `POST /api/v1/conversations/{id}/clear` empties a session (the frontend "New Chat" button uses
  this). Unknown ids are treated as already-cleared.

## Request lifecycle

1. `POST /api/v1/chat` receives `ChatRequest` (`message`, optional `history`, optional `model`).
2. The route handler delegates immediately to `AgentCore.handle_chat` — routes stay thin so a future
   WebSocket route can reuse the same core.
3. `AgentCore` prepends the configured system prompt, trims history to `MAX_HISTORY_MESSAGES`
   (dropping any client-supplied `system` messages), appends the user message.
4. `ModelRouter.get_provider()` returns the active provider; `resolve_model()` applies the
   precedence chain above.
5. The provider performs the network call and returns plain text.
6. `AgentCore` wraps the reply in `ChatResponse` (`reply`, `model`, `provider`, `created_at`).

Errors are mapped at the route boundary:
- `ProviderNotConfigured` → HTTP 503 (e.g. missing `OPENROUTER_API_KEY`)
- `ProviderError` → HTTP 502 (upstream failure, timeout, malformed response)
- Validation problems → HTTP 422 with a `{ "detail": ... }` envelope

## Key abstractions

| Piece | File | Role |
| --- | --- | --- |
| `AIProvider` | `backend/app/providers/base.py` | Abstract interface: `generate(messages, model)` |
| `OpenRouterProvider` | `backend/app/providers/openrouter.py` | OpenRouter Chat Completions over `httpx` |
| `create_provider` | `backend/app/providers/factory.py` | Factory switch keyed on `AI_PROVIDER` |
| `ModelRouter` | `backend/app/agent/model_router.py` | Provider selection + model resolution |
| `ConversationManager` | `backend/app/conversations/manager.py` | Session store, ordering, context windowing |
| `AgentCore` | `backend/app/agent/core.py` | Turn lifecycle and orchestration |
| Settings | `backend/app/core/config.py` | Typed env loading (root `.env`) |

## Extension points (designed for, not yet implemented)

- **Another model provider** (Ollama, llama.cpp, Azure, etc.): subclass `AIProvider`, add a branch
  in `create_provider`, set `AI_PROVIDER=<name>` in `.env`. Nothing else changes.
- **Streaming / WebSocket**: add `generate_stream(...)` returning an async iterator to the provider
  interface, expose `/api/v1/ws` in a new route module that consumes it through `AgentCore`, and swap
  the frontend fetch for a socket client. No rewrite of core logic required.
- **New capabilities** (voice, browser/device control, vision): plug into `AgentCore` as capability
  modules between request parsing and model invocation; the HTTP surface stays stable.

## Shared contract

The wire contract lives in `shared/schemas/chat.schema.json` and is mirrored by:
- backend: `backend/app/models/schemas.py` (Pydantic)
- frontend: `frontend/src/types/chat.ts` (TypeScript)
