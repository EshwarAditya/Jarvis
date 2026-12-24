# TITAN On-Device Privacy Architecture (SIH26171)

## 1. Vision & Core Invariant

The target architecture for Smart India Hackathon problem statement **SIH26171 — ISRO** ("On-device Visual Perception for Light-weight Browser Agents") is built on the foundational principle:

> **"Observe locally, sanitize locally, reason remotely only when necessary."**

### Core Privacy Invariant
**RAW SENSITIVE DATA MUST NEVER BE REQUIRED BY THE SERVER FOR SANITIZATION.**

The target data flow is strictly unidirectional regarding raw context:

```
RAW SCREEN / DOM CONTEXT
          ↓
LOCAL SENSITIVE DETECTION (On-Device)
          ↓
LOCAL REDACTION & MASKING (On-Device)
          ↓
SANITIZED CONTEXT ONLY (Anonymized Tokens & Masked Canvas)
          ↓
REMOTE / LOCAL LLM REASONING
          ↓
STRUCTURED ACTION
          ↓
LOCAL EXECUTION (In-Browser / OS)
```

---

## 2. Phase 1 Implementation: Local Privacy Firewall

In Phase 1, the privacy firewall is located in the client frontend (`frontend/src/lib/privacy/`) and is completely decoupled from cloud transports and external APIs.

### 2.1 Local Detection (`detector.ts`)
- **Deterministic regex matching**: Identifies sensitive patterns including passwords, API keys, bearer tokens, credit/debit payment card numbers, email addresses, and phone numbers.
- **Card verification**: Validates digit sequences against Luhn checksums and standard credit card issuer formats.
- **False-positive mitigation**: Excludes standard conversational nouns ("password policy", "token concept"), IP addresses, semantic version numbers, and small integers.
- **Zero leakage guarantee**: Match reports only yield metadata (`type`, `confidence`, `start`, `end`, `replacementToken`, `source`). Raw secrets are **never** stored, logged, or returned in diagnostic payloads.
- **Stable Token Generation**: Detected secrets receive deterministic anonymized tokens (`[PASSWORD_001]`, `[EMAIL_001]`, `[CARD_001]`, `[TOKEN_001]`, `[PHONE_001]`).

### 2.2 Text Sanitization (`sanitizer.ts`)
- **Offset-safe replacement**: Mutates input text in descending start-offset order to preserve index validity.
- **Invariant verification**: Ensures that no raw sensitive substring persists in the emitted sanitized output.

### 2.3 Visual Redaction (`redactor.ts`)
- **In-memory Canvas masking**: Utilizes HTML5 Canvas / OffscreenCanvas to draw solid, opaque blackout masks over sensitive bounding boxes (`#000000`).
- **Coordinate safety & clamping**: Rejects non-finite numbers, NaN, negative coordinates, and zero-area boxes. Clamps bounding boxes precisely within the source image dimensions.
- **Zero disk & network persistence**: Operates entirely in volatile memory; generates in-memory base64 data URLs without touching persistent storage.

### 2.4 Unified Visual Context (`sanitizeVisualContext`)
- Provides a polymorphic entry point that accepts raw text, screenshots, and bounding boxes.
- Designed as an open extension point so upcoming DOM and OCR perception layers can pass candidate bounding boxes directly into the redactor without altering the privacy engine.

---

## 3. Current Phase Status

### CURRENT PHASE (Phase 1):
- **Implemented**: Client-side regex/text detection + in-memory Canvas visual bounding-box redaction.
- **Test Coverage**: 15 unit test suites verifying detection, sanitization, clamping, dimension preservation, offline execution, and false-positive immunity.
- **Synthetic Test Fixtures**: Developer fixture library in `frontend/src/lib/privacy/fixtures.ts` containing synthetic mock data only.

### NOT YET IMPLEMENTED (Future Phases):
- **DOM Perception**: Extracting semantic accessibility trees and form attributes from active browser tabs.
- **Local OCR**: On-device optical character recognition via WebAssembly/Tesseract.
- **Local ViT / Object Detection**: Micro-models for identifying icons and interactive elements on-device.
- **WebGPU / WebAssembly Inference**: Acceleration runtimes on the client.
- **ONNX Runtime Web**: Executing neural network weights in the browser.
- **Browser Extension (Manifest V3)**: Injecting content scripts and background capture workers.

---

## 4. Roadmap to Full SIH26171 Pipeline

1. **Phase 2 (Browser Extension MV3)**:
   Inject content scripts into active web pages; capture DOM node bounding client rects (`input[type="password"]`, payment forms).
2. **Phase 3 (Sanitized Payload Protocol)**:
   Transmit redacted screenshots alongside filtered, privacy-cleansed DOM trees to `AgentCore`.
3. **Phase 4 (In-Browser Execution)**:
   Execute structured browser actions (`element.click()`, `input.value = ...`) directly via DOM events rather than OS ctypes.
4. **Phase 5 (On-Device Perception Acceleration)**:
   Deploy ONNX Runtime Web / WebGPU for sub-100ms local visual element localization and on-device OCR.
