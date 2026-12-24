# JARVIS — idea.md

## Project Definition

JARVIS is a privacy-first personal AI assistant being developed toward SIH26171:
"On-device Visual Perception for Light-weight Browser Agents".

## Long-term Vision

- Text conversation
- Voice input
- Voice output
- Persistent memory
- Controlled tool execution
- Browser automation
- Screen understanding
- Local computer vision
- Local sensitive/PII detection
- Local visual redaction
- Privacy-preserving remote reasoning
- Safe local action execution
- Futuristic dynamic JARVIS interface

## Long-term Architecture

```
User
→ JARVIS Frontend
→ Text/Voice Input
→ Backend API
→ AgentCore
→ Memory + Reasoning
→ ToolManager
→ Controlled Tool Execution
→ AI Provider
→ Response
→ Text/Voice Output
```

## Privacy Principle

"Observe locally, sanitize locally, reason remotely only when necessary."

## Eventually

```
Screen
→ Local perception
→ Sensitive-data detection
→ Local redaction
→ Sanitized context
→ Remote reasoning
→ Structured action
→ Local execution
```

## Current Backend

- Python
- FastAPI
- AgentCore
- MemoryManager
- OpenRouter provider
- ToolInterface
- ToolRegistry
- ToolManager
- CalculatorTool
- TimeTool

## Current Frontend

- React
- TypeScript
- Vite
- Browser-based JARVIS interface

## Future UI

A lightweight futuristic blue/cyan JARVIS energy orb with states:
- IDLE
- LISTENING
- THINKING
- EXECUTING
- SPEAKING

## Important Note

idea.md describes the long-term vision only.
DO NOT implement future features now.

## Current Priority

Stabilize the existing chat and tool architecture.

## Known Error

```
POST /api/v1/chat → HTTP 500

AttributeError: 'str' object has no attribute 'name'

Location: backend/app/providers/openrouter.py
```

Do not fix it during this task. Fix is deferred to the next task.
