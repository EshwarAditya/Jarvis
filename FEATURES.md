# JARVIS / TITAN — Features & Capabilities

> **Project**: JARVIS (branded in the app UI and API as **TITAN**) — a voice-first, privacy-conscious personal AI assistant with desktop computer-use, screen vision, persistent memory, task management, and web research capabilities.
> **Target Problem Statement**: SIH26171 — *"On-device Visual Perception for Light-weight Browser Agents"* (`"Observe locally, sanitize locally, reason remotely only when necessary."`)

---

## Table of Contents

1. [Project Features Overview](#1-project-features-overview)
2. [Everything JARVIS / TITAN Can Do (Quick Checklist)](#2-everything-jarvis--titan-can-do-quick-checklist)
3. [Dual-Mode Frontend & Voice Interface](#3-dual-mode-frontend--voice-interface)
4. [All 26 Registered Tools](#4-all-26-registered-tools)
5. [Built-In Natural-Language Commands](#5-built-in-natural-language-commands)
6. [Memory, Task History, Workflows & Missions](#6-memory-task-history-workflows--missions)
7. [Vision, Screen Understanding & Visual Automation](#7-vision-screen-understanding--visual-automation)
8. [Safety, Risk Classification & Confirmations](#8-safety-risk-classification--confirmations)
9. [On-Device Privacy Firewall (SIH26171 Phase 1)](#9-on-device-privacy-firewall-sih26171-phase-1)
10. [AI Provider Routing & Reliability](#10-ai-provider-routing--reliability)
11. [API Endpoints Reference](#11-api-endpoints-reference)
12. [Implemented vs. Planned Roadmap](#12-implemented-vs-planned-roadmap)
13. [Known Notes & Platform Caveats](#13-known-notes--platform-caveats)

---

## 1. Project Features Overview

| Area | Key Features |
| --- | --- |
| **Dual-Mode Web UI** | React + TypeScript + Vite interface with futuristic **Orb Mode** and **Chat Mode**, live backend health indicator, and assistant state chip (`Ready`, `Listening`, `Thinking`, `Speaking`, `Error`). |
| **Hands-Free Voice & Barge-In** | Continuous Web Speech API listening for the **"Hey TITAN"** wake phrase, same-utterance command capture, voice **barge-in/interruption** while speaking, and microphone mute/cancel controls. |
| **Speech Output (TTS)** | Browser `SpeechSynthesis` playback with Markdown/code stripping (says *"I've displayed the code in chat."* instead of reading raw code), chunked playback, Stop control, and persisted toggle (`localStorage`). |
| **Rich Chat Rendering** | Custom Markdown renderer supporting headings (`#`–`###`), bold, italic, inline code, fenced code blocks with language labels and **Copy** button, lists, blockquotes, and clickable links. |
| **Visual Lens (Webcam)** | Built-in `CameraPanel` to start/stop webcam stream (`getUserMedia`), capture a PNG frame in-memory, send it to `/api/v1/vision/analyze`, display insights in chat, and speak the summary aloud. |
| **Universal Computer-Use** | 26 registered tools covering app launching, window listing/focusing/safe closing, folder opening, desktop process checks, mouse/keyboard input, system volume/brightness, and hardware device discovery. |
| **Screen Vision & UI Automation** | On-demand in-memory screenshot capture, multimodal visual analysis, UI element localization with confidence & ambiguity checks, visual clicking (`click_element`), and post-action visual verification (`verify_action`). |
| **Web Navigation & Research** | Open allowlisted sites or validated `http`/`https` URLs, launch Google web searches, and fetch/extract readable text from web pages with SSRF protection. |
| **Persistent Semantic Memory** | SQLite-backed memory store (`memory.db`) with token-overlap + optional vector cosine similarity search, importance weighting, duplicate/preference deduplication, and sensitive-data rejection. |
| **Task State, History & Missions** | Multi-turn ephemeral `TaskState` (max 10 steps, 5-min TTL, pause/resume/retry/skip), bounded SQLite `TaskHistoryManager` (max 100 records), saved workflow patterns, and persistent multi-session missions (max 10 active). |
| **Context-Aware Reasoning** | Deterministic intent resolver handling pending confirmations, volume/brightness phrasing, and pronoun/ordinal references (`"it"`, `"that"`, `"the first result"`, `"the other one"`). |
| **Safety & Confirmations** | Allowlists across apps/folders/keys/URLs, dynamic HIGH-risk action evaluation with 120s expiring `ConfirmationManager` (`yes`/`no`), TITAN self-protection from closing itself, rate limiting, and sensitive-data redaction. |
| **On-Device Privacy Firewall** | Offline, zero-network client-side module (`frontend/src/lib/privacy/`) for deterministic PII/secret detection, Luhn-checked payment card detection, offset-safe token anonymization, and HTML5 Canvas blackout redaction. |
| **Resilient AI Routing** | OpenRouter provider with model fallback list, retryable error detection (404/408/429/5xx/timeouts), daily free-quota detection, overall timeout cap (35s), and key/token redaction in errors. |

---

## 2. Everything JARVIS / TITAN Can Do (Quick Checklist)

### Conversation, Reasoning & Productivity
- Answer general questions, brainstorm, explain concepts, write code, and hold multi-turn conversations with bounded context memory.
- Format structured responses cleanly with Markdown headings, lists, bold text, inline code, and fenced code blocks.
- Keep spoken answers concise and voice-friendly while displaying detailed code/text in chat.
- Perform deterministic arithmetic calculations (`calculator`: `+`, `-`, `*`, `/`, `**`, parentheses).
- Tell the current date and time (`current_time`).
- Resolve follow-up references such as *"open it"*, *"close that"*, *"open the first result"*, *"the other one"*, *"turn it up"*, or *"dim the screen"*.

### Voice & Camera Interaction
- Wake hands-free by saying **"Hey TITAN"** followed by a command (e.g., *"Hey TITAN, what time is it?"*).
- Interrupt/barge in while speaking using **"stop"**, **"stop talking"**, **"be quiet"**, **"quiet"**, **"wait"**, **"hold on"**, **"pause"**, **"that's enough"**, or **"Hey TITAN"**.
- Toggle voice output on/off (persisted across reloads) and stop active speech immediately.
- Open the **Visual Lens** webcam panel, capture a frame, and ask TITAN to describe what the camera sees.

### Desktop Apps, Windows & Folders
- Launch allowlisted apps (`open_application`): Calculator, Notepad / Text Editor, Paint, File Explorer, System Settings, Task Manager, Terminal / Windows Terminal / Console, Browser (Edge, Chrome, Firefox).
- List currently visible open application windows (`list_windows`).
- Check whether specific allowlisted apps (or all canonical ones) are currently running (`desktop_status`).
- Bring an allowlisted running app window to the foreground (`focus_window`).
- Gracefully close an open window via `WM_CLOSE` (Windows) or `wmctrl -c` (Linux), including `"this"` / `"current"` foreground window, with ambiguity checks and self-protection so it never closes TITAN itself (`close_window`).
- Open common user folders (`downloads`, `documents`, `desktop`, `pictures`/`photos`, `music`, `videos`, `home`/`user`) or any existing valid directory path (`open_folder`).

### Mouse, Keyboard & System Controls
- Move mouse cursor to exact `(x, y)` coordinates within screen bounds (`mouse_move`).
- Perform `left`, `right`, or `double` clicks at the current position or specified `(x, y)` (`mouse_click`).
- Drag from `(start_x, start_y)` to `(end_x, end_y)` using left or right button with smooth 10-step interpolation (`mouse_drag`).
- Scroll vertically up (positive) or down (negative), bounded to `-50..50` (`mouse_scroll`).
- Type up to 500 Unicode characters into the focused window (`keyboard_type`).
- Press safe single keys (`keyboard_press_key`): `enter`, `escape`, `tab`, `backspace`, `space`, `up`, `down`, `left`, `right`.
- Press keyboard shortcuts up to 5 keys (`keyboard_hotkey`, e.g., `["ctrl", "c"]`, `["alt", "tab"]` — see [Known Notes](#13-known-notes--platform-caveats)).
- Control master audio volume (`volume_control`): `get`, `set` (0–100), `increase`, `decrease`, `mute`, `unmute`.
- Control display brightness (`brightness_control`): `get`, `set` (0–100), `increase`, `decrease` (when supported by display/WMI).
- Discover connected hardware devices (`device_discovery`): `all`, `bluetooth`, `displays`, `audio`, `usb`.

### Screen Vision & Visual UI Interaction
- Capture the current desktop screen in-memory (no disk writes) and describe what's on screen, read text, explain errors, or explain visible code (`take_screenshot`).
- Analyze any base64-encoded screenshot/image or webcam frame (`analyze_screen` / `POST /api/v1/vision/analyze`).
- Locate a visible UI element (button, icon, input field, link, tab, menu item, etc.) with bounding box, center `(x, y)`, visible text, element type, confidence score, and ambiguity detection (`locate_element`).
- Visually locate and click an on-screen element (`click_element`, left/right/double click) — never guesses coordinates; asks for clarification if confidence < 0.60 or multiple candidates exist.
- Visually verify after an action whether an expected outcome actually appeared on screen (`verify_action`, confidence threshold 0.60).

### Web Browsing & Research
- Open allowlisted websites by name (YouTube, Google, GitHub, Stack Overflow, Wikipedia, Reddit, Twitter/X, LinkedIn, Gmail, Facebook, Instagram, Netflix, Amazon, example.com) or any valid `http`/`https` URL in the default browser (`open_url`).
- Search Google in the default browser for queries up to 500 characters (`search_web`).
- Fetch and extract clean readable text (up to 4,000 chars) from public `http`/`https` pages for synthesis and research (`fetch_web_page`), blocking local/private IP ranges and binary downloads.

### Memory, Workflows, Tasks & Missions
- Store personal facts and preferences directly from chat (*"remember this: ..."*, *"don't forget ..."*, *"save this ..."*).
- Recall stored memories (*"what do you remember about me?"*, *"list your memories"*).
- Automatically inject up to 5 relevant recalled memories/preferences (within a 1,500-char budget) into replies.
- Forget specific topics or clear all memories (*"forget about ..."*, *"forget everything"*).
- Query, resume, or delete persistent task history (*"what was I working on?"*, *"show my recent tasks"*, *"what tasks did I finish?"*, *"what did I leave unfinished?"*, *"resume the ... task"*, *"clear completed tasks"*, *"forget all task history"*).
- Save, run, and delete reusable workflow patterns (*"remember this workflow as ..."*, *"run my usual setup"*, *"forget this workflow ..."*).
- Inspect, continue, pause, or cancel persistent multi-session missions (*"active missions"*, *"how far is my ... mission?"*, *"continue my ... mission"*, *"pause my ... mission"*, *"cancel my ... mission"*).
- Control active multi-step tasks in-session (*"pause"*, *"resume"*, *"what next?"*, *"where were we?"*, *"task status"*, *"what went wrong?"*, *"try again"*, *"try another way"*, *"undo that"*).

### On-Device Privacy Protection (Client Module)
- Detect passwords, API keys (`sk-...`, `ghp_...`, key-value assignments), bearer tokens, credit/debit card numbers (Luhn-validated), email addresses, and phone numbers locally with zero network calls.
- Avoid false positives on conversational phrases (*"password policy"*), IP addresses, semantic versions, and small integers.
- Replace detected secrets with stable anonymized tokens (`[PASSWORD_001]`, `[TOKEN_001]`, `[CARD_001]`, `[EMAIL_001]`, `[PHONE_001]`).
- Draw opaque `#000000` blackout masks over sensitive bounding boxes in-memory via HTML5 Canvas / OffscreenCanvas with strict bounds clamping.

---

## 3. Dual-Mode Frontend & Voice Interface

Located in `frontend/src/`:

- **Orb Mode** (`TitanOrb.tsx`, `TitanOrbMini`): Default landing view with animated energy orb shells, 3 rotating orbital rings, glowing core, floating particles, bloom, and state indicator (`idle`, `listening`, `thinking`, `speaking`, `error`). Displays quick-action suggestion chips when idle with no messages.
- **Chat Mode** (`MessageList.tsx`, `ChatInput.tsx`, `MarkdownContent.tsx`): Slide/toggle conversation view showing message count, auto-scrolling message history, thinking indicator, auto-resizing textarea (up to 132px height, 8,000-char limit, `Enter` to send, `Shift+Enter` for newline), and suggestion buttons.
- **Header Controls** (`App.tsx`, `AssistantStatusChip.tsx`): Online/offline backend health dot (`GET /api/v1/health`), live assistant status chip, Stop Speaking button, Voice Output toggle, Visual Lens (Camera) toggle, Orb/Chat toggle, and New Chat button (`POST /api/v1/conversations/{id}/clear`).
- **Voice Input Pipeline** (`useSpeechRecognition.ts`, `useVoiceInput.ts`):
  - States: `disabled`, `ready`, `activated`, `processing`, `speaking`, `error`.
  - Auto-starts always-ready listening for `"Hey TITAN"` when supported (Chrome/Edge recommended), with 300ms restart debounce.
  - Supports same-utterance commands (*"Hey TITAN, open YouTube"*) and a 2-second grace window after wake word alone.
  - **Barge-in / Interrupt**: Detects interrupt phrases while TTS is playing, immediately stops speech, invalidates stale in-flight request tokens, and listens for the follow-up command.
- **Speech Output Pipeline** (`useSpeechOutput.ts`, `lib/tts.ts`):
  - Swappable `TtsEngine` interface backed by `BrowserSpeechSynthesisEngine`.
  - Strips Markdown syntax, links, raw URLs, and fenced code blocks before speaking; splits text into ≤180-character chunks at sentence/word boundaries.
  - Preference persisted in `localStorage` under `titan.voiceOutput`.
- **Camera Panel** (`useCamera.ts`, `CameraPanel.tsx`):
  - Requests video-only `getUserMedia` (ideal 1280×720, `facingMode: "user"`), displays live preview, captures frames as PNG data URIs via canvas, analyzes via `/api/v1/vision/analyze`, appends `[Visual Observation]: ...` to chat, and cleans up media tracks on unmount.
- **Error Handling** (`ErrorBanner.tsx`): Dismissible banners for backend/network, voice, and speech errors.

---

## 4. All 26 Registered Tools

All tools are registered in `backend/app/main.py` and executed strictly through `ToolManager.validate_and_execute()` (schema validation → dynamic risk evaluation → execution → structured `ToolResult`). Base permission for all registered tools is `LOW`, with dynamic escalation to `HIGH` (requiring explicit confirmation) by `backend/app/tools/safety.py`.

### Utilities & Information (2)

| Tool | Description | Key Limits / Safety |
| --- | --- | --- |
| `calculator` | Evaluates arithmetic expressions (`+ - * / ** ()`). | Strips non-numeric/operator chars before evaluation. |
| `current_time` | Returns current local date/time (`datetime` ISO-8601 + formatted string). | No arguments; deterministic. |

### Web Navigation & Research (3)

| Tool | Description | Key Limits / Safety |
| --- | --- | --- |
| `open_url` | Opens allowlisted site names (18 aliases incl. YouTube, Google, GitHub, Gmail, Wikipedia, Reddit, etc.) or valid `http`/`https` URLs in the default browser. | Blocks `javascript:`, `data:`, `file:` schemes; uses `webbrowser.open` (no shell). |
| `search_web` | Opens a Google search in the default browser. | Query max 500 chars; URL-encoded with `quote_plus`; no shell. |
| `fetch_web_page` | Fetches and extracts readable text from an `http`/`https` page (strips scripts, styles, nav, footer, SVG). | SSRF protection blocks `localhost`, `127.x`, `0.0.0.0`, `::1`, `10.x`, `192.168.x`, `172.16–31.x`; 10s timeout; rejects PDF/octet-stream/zip; max 4,000 chars returned. |

### Desktop Applications, Windows & Files (6)

| Tool | Description | Key Limits / Safety |
| --- | --- | --- |
| `open_application` | Launches allowlisted desktop apps (Calculator, Notepad, Paint, File Explorer, Settings, Task Manager, Terminal, Browser/Edge/Chrome/Firefox). | `shell=False`; strict `APP_ALLOWLIST`; Windows path resolution + Linux fallbacks. |
| `list_windows` | Lists visible running application windows with titles (and PIDs/images). | Windows: Win32 `EnumWindows` with `tasklist /v /fo csv` fallback; Linux: `wmctrl -l`. |
| `focus_window` | Brings an allowlisted running app window to the foreground (`SW_RESTORE` + `SetForegroundWindow`). | Strict `FOCUS_ALLOWLIST` (Calculator, Notepad/Editor, File Explorer, Browser/Edge/Chrome/Firefox); Linux: `wmctrl -a`. |
| `close_window` | Sends a graceful close signal (`WM_CLOSE` on Windows, `wmctrl -c` on Linux) to a window or `"this"`/`"current"`. | Rejects shell metacharacters / `taskkill` / `kill` / `rm` / `del`; **protects TITAN/python/uvicorn** from self-closing; asks to clarify if multiple matches; dynamic HIGH-risk check for terminal/PowerShell/regedit. |
| `desktop_status` | Reports OS and whether specific (or all 8 canonical) allowlisted apps are running. | Uses `tasklist /fo csv /nh` (Windows) or `ps -A -o comm=` (Linux); `shell=False`. |
| `open_folder` | Opens safe folder aliases (`downloads`, `documents`, `desktop`, `pictures`, `music`, `videos`, `home`) or an existing directory path in File Explorer / `xdg-open`. | Verifies path exists and is a directory; `shell=False`. |

### System Hardware & Devices (3)

| Tool | Description | Key Limits / Safety |
| --- | --- | --- |
| `volume_control` | Controls Windows master audio volume (`increase`, `decrease`, `set`, `mute`, `unmute`, `get`), 0–100%. | Uses `pycaw` / `comtypes` CoreAudio on Windows; safe simulation fallback if unavailable/non-Windows. |
| `brightness_control` | Adjusts Windows monitor brightness (`increase`, `decrease`, `set`, `get`), 0–100%. | Uses `wmi` on Windows; returns clear error if display lacks software brightness control. |
| `device_discovery` | Lists connected devices by category: `all`, `bluetooth`, `displays`, `audio`, `usb`. | Uses `pycaw`, Win32 `GetSystemMetrics(SM_CMONITORS)`, and WMI `Win32_PnPEntity` (capped to 5 Bluetooth and 5 USB/HID items). |

### Mouse & Keyboard Control (7)

All input tools share a 50ms minimum rate limit (`MIN_INPUT_INTERVAL_SECONDS = 0.05`) and run through `InputBackend` (`WindowsCtypesInputBackend` with Per-Monitor DPI awareness on Windows, `MockInputBackend` elsewhere).

| Tool | Description | Key Limits / Safety |
| --- | --- | --- |
| `mouse_move` | Moves cursor to pixel coordinates `(x, y)`. | Strictly validated inside `[0..screen_w, 0..screen_h]`. |
| `mouse_click` | Clicks `left`, `right`, or `double` at current cursor or optional `(x, y)`. | Coordinates bounds-checked; dynamic HIGH-risk confirmation if `target` describes sensitive/destructive action. |
| `mouse_drag` | Drags `left` or `right` button from `(start_x, start_y)` to `(end_x, end_y)` in 10 smooth steps. | Both start and end coordinates bounds-checked. |
| `mouse_scroll` | Scrolls vertical mouse wheel (`WHEEL_DELTA = 120`). | Amount bounded to `-50..50` (positive = up, negative = down). |
| `keyboard_type` | Types Unicode text via Win32 `SendInput` (`KEYEVENTF_UNICODE`). | Max 500 chars; dynamic HIGH-risk confirmation for destructive shell commands (`rm -rf`, `del /f`, `del /s`, `format c:`, `drop database`, `sudo rm`, `rd /s /q`, `rmdir /s /q`). |
| `keyboard_press_key` | Presses a single allowlisted key. | Only `enter`, `escape`, `tab`, `backspace`, `space`, `up`, `down`, `left`, `right`. |
| `keyboard_hotkey` | Presses up to 5 keys in order and releases in reverse order. | Schema validates against `HOTKEY_KEYS_VK` (nav, modifiers, `f1`–`f12`, `a`–`z`, `0`–`9`). See [Known Notes](#13-known-notes--platform-caveats). |

### Screen Vision & Visual Automation (4 + 1)

| Tool | Description | Key Limits / Safety |
| --- | --- | --- |
| `take_screenshot` | Captures current screen on-demand in-memory (PIL `ImageGrab`, fallback Windows PowerShell `System.Drawing`), gathers active/visible window titles, and analyzes via `VisionManager`. | Max 1920px dimension; no disk writes; invalidates & updates 15s `ScreenObservationCache`; sensitive queries blocked and output redacted. |
| `analyze_screen` | Analyzes a provided base64 image or data URI and returns structured `ScreenObservation` (summary, UI elements with bounding boxes, extracted text). | Base64 validation + 10MB max image size; updates observation cache. |
| `locate_element` | Finds a target UI element on-screen (captures screen if `image_data` omitted) and returns `TargetLocation` (`found`, `box`, `x`, `y`, `confidence`, `ambiguous_candidates`, `clarification_needed`). | Default `min_confidence = 0.60`; rejects out-of-bounds coords and ambiguous matches (>1 candidate). |
| `click_element` | Combines `locate_element` + bounds validation + `mouse_move` + `mouse_click` (`left`, `right`, `double`). | Never guesses coordinates; refuses to click on low confidence or ambiguity; dynamic HIGH-risk check for delete/send/checkout/purchase/security targets. |
| `verify_action` | Captures a fresh screen after an action and verifies whether an expected visual outcome occurred (`VisualVerificationResult`). | Default `min_confidence = 0.60`; invalidates old cache; returns `success=False` if not visually confirmed. |

*(Total: 2 + 3 + 6 + 3 + 7 + 5 = **26 tools**.)*

---

## 5. Built-In Natural-Language Commands

`AgentCore` (`backend/app/agent/core.py`) intercepts specific deterministic command flows before/alongside the LLM tool-calling loop:

| Category | Example Phrases |
| --- | --- |
| **Confirmations** (only when a pending HIGH-risk action exists) | Confirm: `"yes"`, `"yes, do it"`, `"go ahead"`, `"confirm"`, `"proceed"`, `"do it"`, `"ok"`, `"sure"`, `"affirmative"` · Cancel: `"no"`, `"cancel"`, `"don't do that"`, `"cancel that"`, `"never mind"`, `"abort"`, `"stop"` |
| **Save Memory** | `"remember this: ..."`, `"remember that ..."`, `"don't forget ..."`, `"save this ..."`, `"keep this in memory ..."` |
| **Recall Memories** | `"what do you remember about me"`, `"what do you remember"`, `"list your memories"`, `"show me what you remember"` |
| **Forget Memories** | `"forget about ..."`, `"forget that ..."`, `"delete memory about ..."`, `"erase memory ..."`, `"forget everything"` |
| **Task History** | `"what was I working on?"`, `"what did we do yesterday?"`, `"what tasks did I finish?"`, `"what did I leave unfinished?"`, `"show my recent tasks"`, `"did I finish the ... task"`, `"resume the ... task"`, `"continue that task"`, `"clear completed tasks"`, `"forget that task"`, `"delete the ... task"`, `"forget all my task history"` |
| **Workflow Patterns** | `"remember this workflow as <name>"`, `"save this workflow"`, `"run my usual setup"`, `"do my <name>"`, `"forget this workflow <name>"`, `"forget my usual setup"` |
| **Persistent Missions** | `"active missions"`, `"list my missions"`, `"how far is my <name> mission?"`, `"continue my <name> mission"`, `"pause my <name> mission"`, `"cancel my <name> mission"` |
| **Active Task Controls** | `"pause"`, `"resume"`, `"continue"`, `"what next?"`, `"what was I doing?"`, `"where were we?"`, `"how far are we?"`, `"task status"`, `"what changed?"`, `"what went wrong?"`, `"why did that fail?"`, `"try again"`, `"retry"`, `"try another way"`, `"undo that"` |
| **Reference Resolution** | `"turn it up/down"`, `"make it louder/quieter"`, `"make it brighter/dimmer"`, `"dim the screen"`, `"open it"`, `"close it"`, `"open the first result"`, `"open the second result"`, `"the other one"` |

---

## 6. Memory, Task History, Workflows & Missions

- **Session Conversations** (`ConversationManager`, in-memory):
  - Per-`conversation_id` `asyncio.Lock` prevents concurrent turn corruption.
  - Bounded defaults: `MAX_CONTEXT_MESSAGES=40`, `MAX_CONTEXT_CHARACTERS=24000`, `MAX_STORED_CONVERSATIONS=100` (LRU eviction), `MAX_STORED_MESSAGES_PER_CONVERSATION=200`.
  - Tracks ephemeral `ShortTermContext` (last tool, args, referenced URL/app/folder/calc/search/UI element), `BoundedConversationSummary`, `WorkspaceSnapshot` schema (60s TTL), and `active_task` (`TaskState`).
  - Failed inferences without executed tools roll back the unanswered user message so retries never duplicate turns.
- **Persistent Semantic Memory** (`MemoryManager`, SQLite `memory.db`):
  - Full CRUD + soft-delete (`active=0`) + hard clear.
  - Stores `content`, `type`, `category`, `metadata`, `source`, `vector_json`, `importance`, timestamps.
  - Privacy guard rejects entries matching passwords, secrets, tokens, API keys, Bearer tokens, or base64 images.
  - Deduplicates exact matches and updates matching user preferences in-place (e.g., `mode`, `theme`, `editor`, `concise`, `metric`, `imperial`, `units`).
  - Relevance search combines exact substring bonus (`0.5`), token-overlap cosine-like score (with stop-word filtering), optional vector cosine similarity, and importance multiplier (clamped `0.5..1.5`).
- **Task History** (`TaskHistoryManager`, SQLite `task_history.db`):
  - Bounded to **100 records** (oldest automatically pruned).
  - Sensitive-data check prevents storing credentials.
  - Supports status filtering (`completed`, `unfinished`, etc.), keyword search, capped recall (max 5 results), voice-friendly summaries (2,000-char budget), single/matching/completed deletion, and full clear.
- **Workflow Patterns** (`WorkflowPatternManager`, stored in `memory.db` as `type='workflow_pattern'`):
  - Stores reusable step sequences (max 10 steps) with frequency tracking and `importance=1.5`.
- **Persistent Missions** (`PersistentMissionManager`, stored in `memory.db` as `type='persistent_mission'`):
  - Tracks multi-session objectives (max 10 active/paused/blocked missions, max 20 steps, max 10 references, max 3 replanning cycles) and resumes into a fresh ephemeral `TaskState` without restoring stale approvals or credentials.

---

## 7. Vision, Screen Understanding & Visual Automation

- **Pluggable `VisionProvider` Interface** (`backend/app/vision/processor.py`):
  - Active provider: `OpenRouterVisionProvider` (`backend/app/vision/openrouter.py`), configured automatically at startup when `OPENROUTER_API_KEY` is present using `OPENROUTER_VISION_MODEL` (default: `dots-studio/dots-3-note-preview:free`).
  - `MockVisionProvider` included for deterministic automated tests.
- **Validation & Safety** (`VisionManager`):
  - Validates base64 encoding / strips data URI headers; enforces **10 MB** max image size.
  - Blocks sensitive vision prompts (`password`, `passwd`, `pin`, `api key`, `secret token`, `credit card`, `debit card`, `cvv`, `ssn`, `social security`).
  - Redacts detected sensitive patterns from returned `summary`, `extracted_text`, and element `label` fields.
- **In-Memory Observation Cache** (`ScreenObservationCache`):
  - 15-second TTL, strictly in-memory (never persisted to disk or long-term memory), invalidated on every fresh screenshot or verification.
- **Element Localization & Verification** (`locate.py`, `verify_action.py`):
  - Prompts vision model for strict JSON bounding boxes and confidence scores; validates JSON, screen bounds, ambiguity count, and minimum confidence threshold (`0.60`).

---

## 8. Safety, Risk Classification & Confirmations

- **Dynamic Risk Evaluation** (`backend/app/tools/safety.py`):
  - Flags HIGH-risk visual/mouse clicks matching destructive or sensitive targets: file deletion/wiping, sending messages/emails/posts, checkout/order/payment/fund transfers, purchases, password/security/firewall/antivirus/registry changes.
  - Flags HIGH-risk `keyboard_type` containing destructive commands (`rm -rf`, `del /f`, `del /s`, `format c:`, `drop database`, `sudo rm`, `rd /s /q`, `rmdir /s /q`).
  - Flags HIGH-risk `close_window` for system windows (`registry`, `regedit`, `format`, `command prompt`, `powershell`, `terminal`).
- **Confirmation Manager** (`backend/app/tools/confirmation.py`):
  - In-memory store (1 pending action per conversation, max 100 pending, default expiry **120 seconds**).
  - Removes pending entry before executing so double-execution cannot occur.
  - Unrelated words like `"yes"` when no pending action exists fall through as normal conversation.
- **Loop & Budget Guards** (`AgentCore`):
  - Max `MAX_TOOL_CALLS_PER_REQUEST` (default `5`) tool calls and max `3` loop iterations per user turn.
  - Deduplicates identical `(tool_name, args)` signatures within a turn to prevent infinite loops.
  - Paused `TaskState` blocks tool execution until resumed.
  - Response sanitizer strips accidental `[Tool result: ...]`, `[System note: ...]`, raw dict/JSON payloads, tracebacks, and internal field names (`vector_json`, `memory_id`, `tool_call_id`).
- **Sensitive Data Redaction**:
  - Backend regex redaction for Bearer/API tokens, credit cards, and password key-value pairs in both vision outputs and memory writes.
  - OpenRouter error messages redact `sk-...` and `Bearer ...` tokens.

---

## 9. On-Device Privacy Firewall (SIH26171 Phase 1)

Located in `frontend/src/lib/privacy/` (documented in [docs/PRIVACY_ARCHITECTURE.md](docs/PRIVACY_ARCHITECTURE.md)):

- **100% Offline & Zero-Dependency**: Never makes network calls, writes to disk, or logs raw secret values.
- **Detection (`detector.ts`)**: Passwords, Bearer tokens, API keys (`api_key`, `secret_key`, `token`, `secret`, `sk-...`, `ghp_...`), payment card numbers (Luhn checksum + 15/16-digit validation), email addresses, and phone numbers (filtering IPs and semver strings). Excludes common English follow-words (*"password policy"*).
- **Text Sanitization (`sanitizer.ts`)**: Descending-offset replacement emitting deterministic anonymized tokens (`[PASSWORD_001]`, `[TOKEN_001]`, `[CARD_001]`, `[EMAIL_001]`, `[PHONE_001]`).
- **Visual Redaction (`redactor.ts`)**: HTML5 `Canvas` / `OffscreenCanvas` blackout masking (`#000000`) with `clampBoundingBox` rejecting NaN, non-finite, zero-area, or out-of-bounds boxes (plus headless test simulation fallback).
- **Unified Entry Point**: `sanitizeVisualContext()` accepting text, image source, and sensitive bounding boxes.
- **Test Suite & Synthetic Fixtures**: `fixtures.ts` + 15 automated test suites (`A`–`O`) in `src/lib/privacy/__tests__/privacy.test.ts` run via `npm test`.
- **Browser Extension Contracts**: TypeScript schema definitions for future MV3 DOM perception in `frontend/browser-extension/types.ts` (ensuring raw sensitive input values never enter snapshots and URLs omit query strings/hashes).

---

## 10. AI Provider Routing & Reliability

- **Model Resolution Precedence** (`ModelRouter`): request override (`model`) → `OPENROUTER_MODEL` env var → `default_model` in `config/models.json`.
- **Curated Catalog** (`config/models.json`): Llama 3.3 70B Instruct (free), Gemini 2.0 Flash (free), GPT-4o mini, Claude 3.5 Sonnet.
- **OpenRouter Resilience** (`OpenRouterProvider`):
  - Separate `httpx.Timeout` limits (connect 10s, read 30s, write/pool 10s) plus overall `asyncio.wait_for` cap (35s when `REQUEST_TIMEOUT_SECONDS > 15`).
  - Deduplicated primary + `OPENROUTER_FALLBACK_MODELS` attempt list capped at `OPENROUTER_MAX_MODEL_ATTEMPTS` (default `3`).
  - Automatic fallback on timeouts, network errors, HTTP `404` ("No endpoints found"), `408`, `429`, `502`, `503`, `504`, and rate-limit responses.
  - Detects account-level daily free-quota exhaustion (`free-models-per-day`) and skips remaining free fallbacks (only trying paid fallbacks if configured).
  - Clean user-facing natural fallback responses when LLM summarization fails after tools already executed.

---

## 11. API Endpoints Reference

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Basic service metadata (`service`, `version`, `docs_url`, `health_url`). |
| `GET` | `/api/v1/health` | Health check returning status, service name, version, active default model, timestamp. |
| `POST` | `/api/v1/chat` | Main chat & tool-orchestration endpoint (`message`, optional `conversation_id`, optional `model`). |
| `POST` | `/api/v1/conversations/{conversation_id}/clear` | Clears an in-memory session's messages, short-term context, and active task. |
| `POST` | `/api/v1/memory` | Add a persistent memory entry (rejects sensitive data with HTTP 400). |
| `GET` | `/api/v1/memories` | List memories (filter by `mem_type`, `category`, `active_only`, `limit` 1–200). |
| `GET` | `/api/v1/memories/search` | Semantic memory search (`q`, `limit` 1–20, `min_score` 0–1, optional `mem_type`). |
| `GET` | `/api/v1/memory/{memory_id}` | Retrieve a single memory by ID. |
| `PUT` | `/api/v1/memory/{memory_id}` | Update a memory's content, metadata, category, or importance. |
| `DELETE` | `/api/v1/memory/{memory_id}` | Soft-delete a memory (`active=0`). |
| `DELETE` | `/api/v1/memories` | Hard-delete all memories. |
| `POST` | `/api/v1/vision/analyze` | Validate and analyze a base64 image or data URI with an optional prompt. |

Interactive Swagger docs are available at `http://localhost:8000/docs` when the backend is running.

---

## 12. Implemented vs. Planned Roadmap

### Implemented Today
- Dual-mode React UI (Orb Mode + Chat Mode), Markdown & code-block renderer, backend health indicator.
- Always-ready `"Hey TITAN"` wake-word voice input, barge-in interruption, and browser TTS output.
- Webcam Visual Lens (`CameraPanel`) + `/api/v1/vision/analyze`.
- 26 registered backend tools covering apps, windows, folders, input, audio/brightness, devices, web, vision, and visual automation.
- SQLite semantic memory, task history, saved workflow patterns, and persistent mission storage.
- Dynamic HIGH-risk confirmation system, safety allowlists, SSRF blocking, and credential redaction.
- OpenRouter model fallback routing and free-tier quota handling.
- Client-side SIH26171 Phase 1 Privacy Firewall (`frontend/src/lib/privacy/`) + 15 automated test suites.
- MV3 browser-extension TypeScript schema definitions (`frontend/browser-extension/types.ts`).

### Planned / Not Yet Implemented
- **Full Browser Extension (MV3)**: Content scripts and background capture workers extracting live DOM trees and bounding rects.
- **Local OCR**: On-device optical character recognition (e.g., WebAssembly / Tesseract).
- **On-Device Vision Models**: Local ViT / micro object detection via ONNX Runtime Web / WebGPU.
- **Sanitized Payload Protocol**: Automatically piping privacy-firewall redacted screenshots & DOM trees into `AgentCore`.
- **In-Browser DOM Action Execution**: Direct `element.click()` / `input.value` execution instead of OS ctypes.
- **Streaming / WebSocket Transport**: `/api/v1/ws` streaming responses (architecture ready via `AIProvider` and `AgentCore`).
- **Additional LLM Providers**: Local models (Ollama, llama.cpp) or other cloud providers behind `AIProvider`.

---

## 13. Known Notes & Platform Caveats

- **Primary OS target**: Desktop automation (Win32 `ctypes`, `tasklist`, `WM_CLOSE`, `pycaw`, `wmi`, PowerShell screenshot fallback) is built primarily for **Windows**; Linux has basic support for app launching, `xdg-open`, and `wmctrl`, while unsupported input/hardware tools fall back to safe mocks.
- **Optional Python packages**: `backend/requirements.txt` lists core dependencies (`fastapi`, `uvicorn[standard]`, `httpx`, `pydantic`, `pydantic-settings`). Full native Windows features additionally use `pycaw` + `comtypes` (audio volume/discovery), `wmi` (brightness/Bluetooth/USB discovery), and `Pillow` (`ImageGrab` screenshot capture, otherwise PowerShell `System.Drawing` is used).
- **`keyboard_hotkey` backend note**: `KeyboardHotkeyTool.validate_args` checks keys against `HOTKEY_KEYS_VK` (including modifiers, function keys, and alphanumerics), whereas `WindowsCtypesInputBackend.hotkey()` currently resolves virtual-key codes from `SAFE_KEYS_VK` (`SINGLE_PRESS_KEYS_VK`).
- **In-memory vs. persisted state**: Conversation transcripts, `ShortTermContext`, `TaskState`, `ScreenObservationCache`, and pending confirmations are kept **in memory** only (reset on backend restart). Memories, workflows, missions, and task history persist in local SQLite databases (`backend/app/memory/memory.db`, `task_history.db`, git-ignored).
- **Browser support for voice**: Continuous Web Speech API recognition works best in Chromium-based browsers (Chrome / Edge). Browsers without `SpeechRecognition` hide the mic controls cleanly.
- **Legacy planning file**: `idea.md` captures early project notes and a historical known bug note; the current codebase has progressed well past that initial milestone.
