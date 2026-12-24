import { useCallback, useEffect, useRef, useState } from "react";
import { AssistantStatusChip } from "./components/AssistantStatusChip";
import { CameraPanel } from "./components/CameraPanel";
import { ChatInput } from "./components/ChatInput";
import { ErrorBanner } from "./components/ErrorBanner";
import { TitanOrb, TitanOrbMini } from "./components/TitanOrb";
import { MessageList } from "./components/MessageList";
import { CameraIcon, CancelIcon, MicIcon, SpeakerOffIcon, SpeakerOnIcon, StopIcon } from "./components/icons";
import { useCamera } from "./hooks/useCamera";
import { useSpeechOutput } from "./hooks/useSpeechOutput";
import { useVoiceInput } from "./hooks/useVoiceInput";
import { analyzeVision, checkHealth, clearConversation, sendChat } from "./lib/api";
import { createId } from "./lib/utils";
import type { AssistantState, ChatStatus, UiMessage } from "./types/chat";

export default function App() {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [status, setStatus] = useState<ChatStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState<boolean | null>(null);
  const [chatOpen, setChatOpen] = useState(false);
  const [cameraPanelOpen, setCameraPanelOpen] = useState(false);
  const [analyzingCamera, setAnalyzingCamera] = useState(false);
  const [cameraVisionSummary, setCameraVisionSummary] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const chatRef = useRef<HTMLElement | null>(null);
  const stickToBottomRef = useRef(true);
  const draftBeforeVoiceRef = useRef("");
  const markDoneRef = useRef<() => void>(() => {});

  const camera = useCamera();

  const {
    enabled: speechEnabled,
    supported: speechSupported,
    speaking,
    speechError,
    say: sayResponse,
    stop: stopSpeaking,
    toggle: toggleSpeech,
    dismissError: dismissSpeechError,
  } = useSpeechOutput();

  useEffect(() => {
    checkHealth()
      .then(() => setConnected(true))
      .catch(() => setConnected(false));
  }, []);

  useEffect(() => {
    if (stickToBottomRef.current) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages, status, chatOpen]);

  const appendMessage = useCallback((role: UiMessage["role"], content: string) => {
    setMessages((previous) => [
      ...previous,
      { id: createId(), role, content, at: Date.now() },
    ]);
  }, []);

  const handleChatScroll = useCallback(() => {
    const element = chatRef.current;
    if (!element) return;
    const distanceFromBottom =
      element.scrollHeight - element.scrollTop - element.clientHeight;
    stickToBottomRef.current = distanceFromBottom < 90;
  }, []);

  const sendMessage = useCallback(
    async (text: string) => {
      const activeConversationId = conversationId;
      const requestToken = ++activeRequestTokenRef.current;
      stopSpeaking();
      stickToBottomRef.current = true;
      appendMessage("user", text);
      setDraft("");
      setStatus("loading");
      setError(null);
      try {
        const response = await sendChat(text, activeConversationId);
        if (requestToken !== activeRequestTokenRef.current) {
          // Request became stale due to interruption
          return;
        }
        setConversationId(response.conversation_id);
        appendMessage("assistant", response.reply);
        setStatus("idle");
        sayResponse(response.reply);
      } catch (sendError) {
        if (requestToken !== activeRequestTokenRef.current) return;
        setError(sendError instanceof Error ? sendError.message : "Unexpected error.");
        setStatus("error");
        setDraft(text);
      } finally {
        if (requestToken === activeRequestTokenRef.current) {
          markDoneRef.current();
        }
      }
    },
    [appendMessage, conversationId, sayResponse, stopSpeaking],
  );

  const activeRequestTokenRef = useRef(0);

  const voice = useVoiceInput({
    onFinalTranscript: (text) => {
      void sendMessage(text);
    },
    onDiscard: () => setDraft(draftBeforeVoiceRef.current),
    onInterrupt: () => {
      stopSpeaking();
      activeRequestTokenRef.current += 1; // Invalidate any in-flight response from speaking
    },
    isSpeaking: speaking,
  });

  useEffect(() => {
    markDoneRef.current = voice.markDone;
  }, [voice.markDone]);

  useEffect(() => {
    if (voice.voiceState === "activated") {
      setDraft(voice.interimText);
    }
  }, [voice.interimText, voice.voiceState]);

  const assistantState: AssistantState =
    speaking
      ? "speaking"
      : voice.voiceState === "activated"
        ? "listening"
        : status === "loading" || voice.voiceState === "processing"
          ? "thinking"
          : error !== null
            ? "error"
            : "idle";

  const handleMicPress = useCallback(() => {
    if (status === "loading" || voice.voiceState === "processing") return;
    if (voice.voiceState === "activated") {
      voice.cancel();
      return;
    }
    if (voice.voiceState === "error") voice.dismissError();
    draftBeforeVoiceRef.current = draft;
    stopSpeaking();
    voice.toggleVoice();
  }, [draft, status, stopSpeaking, voice]);

  const handleCancelVoice = useCallback(() => {
    voice.cancel();
  }, [voice]);

  const handleSuggestion = useCallback(
    (text: string) => {
      if (status === "loading") return;
      setDraft(text);
      setChatOpen(true);
    },
    [status],
  );

  const handleAnalyzeCamera = useCallback(async () => {
    if (!camera.active) {
      setCameraError("Please start the camera first.");
      return;
    }
    const frame = camera.captureFrame();
    if (!frame) {
      setCameraError("Could not capture frame from camera stream.");
      return;
    }

    setAnalyzingCamera(true);
    setCameraError(null);
    try {
      const result = await analyzeVision(frame, "Describe what is visible in this camera frame.");
      if (result.success) {
        const summary = result.summary || (result.extracted_text.length ? result.extracted_text.join(". ") : "Visual scene analyzed.");
        setCameraVisionSummary(summary);
        appendMessage("assistant", `[Visual Observation]: ${summary}`);
        sayResponse(summary);
      } else {
        setCameraError(result.error || "Could not analyze camera frame.");
      }
    } catch (err: unknown) {
      setCameraError(err instanceof Error ? err.message : "Vision analysis failed.");
    } finally {
      setAnalyzingCamera(false);
    }
  }, [appendMessage, camera, sayResponse]);

  const isVoiceListening = voice.voiceState === "activated";

  const startNewChat = useCallback(() => {
    if (status === "loading") return;
    if (voice.voiceState === "activated") voice.cancel();
    stopSpeaking();
    const previousId = conversationId;
    stickToBottomRef.current = true;
    setMessages([]);
    setDraft("");
    setStatus("idle");
    setError(null);
    setConversationId(null);
    if (previousId !== null) {
      void clearConversation(previousId).catch(() => undefined);
    }
  }, [conversationId, status, stopSpeaking, voice]);

  return (
    <div className={`app ${chatOpen ? "app-chat-mode" : "app-orb-mode"}`}>
      <header className="app-header">
        <span className="brand-group">
          <TitanOrbMini state={assistantState} />
          <span
            className={`status-dot ${
              connected === null ? "checking" : connected ? "online" : "offline"
            }`}
          />
          <h1 className="brand-title">TITAN</h1>
          <AssistantStatusChip state={assistantState} />
        </span>
        <span className="header-actions">
          {speaking && (
            <button
              type="button"
              className="icon-button compact"
              onClick={stopSpeaking}
              title="Stop speaking"
              aria-label="Stop speaking"
            >
              <StopIcon />
            </button>
          )}
          {speechSupported && (
            <button
              type="button"
              className={`icon-button compact${speechEnabled ? " toggle-active" : ""}`}
              onClick={toggleSpeech}
              title={speechEnabled ? "Disable voice output" : "Enable voice output"}
              aria-label={speechEnabled ? "Disable voice output" : "Enable voice output"}
              aria-pressed={speechEnabled}
            >
              {speechEnabled ? <SpeakerOnIcon /> : <SpeakerOffIcon />}
            </button>
          )}
          <button
            type="button"
            className={`icon-button compact${cameraPanelOpen ? " toggle-active" : ""}`}
            onClick={() => setCameraPanelOpen((c) => !c)}
            title={cameraPanelOpen ? "Close Visual Lens" : "Open Visual Lens (Camera)"}
            aria-label={cameraPanelOpen ? "Close Visual Lens" : "Open Visual Lens (Camera)"}
            aria-pressed={cameraPanelOpen}
          >
            <CameraIcon />
          </button>
          <button
            type="button"
            className={`chat-toggle-header ${chatOpen ? "active" : ""}`}
            onClick={() => setChatOpen((o) => !o)}
            aria-expanded={chatOpen}
            aria-controls="chat-panel"
          >
            {chatOpen ? "Orb" : `Chat${messages.length > 0 ? ` (${messages.length})` : ""}`}
          </button>
          <button
            type="button"
            className="new-chat-button"
            onClick={startNewChat}
            disabled={status === "loading"}
          >
            New Chat
          </button>
        </span>
      </header>

      {!chatOpen ? (
        <main className="orb-stage">
          <TitanOrb state={assistantState} />

          <div className="orb-hint" aria-live="polite">
            {voice.voiceState === "ready" && "Listening for 'Hey TITAN'"}
            {voice.voiceState === "activated" && "Listening…"}
            {voice.voiceState === "disabled" && "Microphone paused (click to enable)"}
            {voice.voiceState === "processing" && "Thinking…"}
            {speaking && "Speaking…"}
            {assistantState === "error" && "Something went wrong"}
          </div>

          {/* Orb Mode Controls */}
          {voice.supported ? (
            <div className="orb-mic-row">
              <button
                type="button"
                className={`orb-mic-button ${voice.voiceState}`}
                onClick={handleMicPress}
                disabled={status === "loading" || voice.voiceState === "processing"}
                aria-label={
                  voice.voiceState === "activated"
                    ? "Cancel listening"
                    : voice.voiceState === "ready"
                      ? "Mute microphone"
                      : voice.voiceState === "disabled"
                        ? "Enable always-ready microphone"
                        : "Voice input"
                }
                aria-pressed={voice.voiceState === "activated" || voice.voiceState === "ready"}
                title={
                  voice.voiceState === "activated"
                    ? "Listening for command (click to cancel)"
                    : voice.voiceState === "ready"
                      ? "Always-ready: Say 'Hey TITAN' (click to mute)"
                      : voice.voiceState === "disabled"
                        ? "Microphone muted (click to enable)"
                        : voice.voiceState === "error"
                          ? "Retry voice input"
                          : "Start voice input"
                }
              >
                {voice.voiceState === "activated" ? <StopIcon /> : <MicIcon />}
              </button>
              {voice.voiceState === "activated" && (
                <button
                  type="button"
                  className="orb-mic-cancel"
                  onClick={handleCancelVoice}
                  aria-label="Cancel listening"
                >
                  <CancelIcon /> Cancel
                </button>
              )}
            </div>
          ) : (
            <p className="orb-voice-unsupported">Voice input not supported in this browser. Try Chrome or Edge.</p>
          )}

          {/* Transcript near orb */}
          {voice.voiceState === "activated" && (
            <div className="orb-transcript" aria-live="polite" aria-atomic="true">
              {voice.interimText ? `"${voice.interimText}"` : "Listening… speak now"}
            </div>
          )}
          {voice.voiceState === "processing" && (
            <div className="orb-transcript processing" aria-live="polite">
              Processing…
            </div>
          )}
          {speaking && (
            <button
              type="button"
              className="orb-stop-speaking"
              onClick={stopSpeaking}
              aria-label="Stop speaking"
            >
              <StopIcon /> Stop speaking
            </button>
          )}

          {cameraPanelOpen && (
            <div style={{ maxWidth: 480, width: "100%", marginTop: 12 }}>
              <CameraPanel
                active={camera.active}
                videoRef={camera.videoRef}
                onStart={() => {
                  void camera.startCamera();
                }}
                onStop={camera.stopCamera}
                onAnalyze={handleAnalyzeCamera}
                analyzing={analyzingCamera}
                visionSummary={cameraVisionSummary}
                error={cameraError || camera.error}
              />
            </div>
          )}

          {messages.length === 0 && !isVoiceListening && (
            <div style={{ display: "flex", gap: 8, marginTop: 4, flexWrap: "wrap", justifyContent: "center" }}>
              {["What can you do?", "Explain black holes simply.", "Plan a productive day."].map((s) => (
                <button
                  key={s}
                  type="button"
                  className="quick-action-btn"
                  onClick={() => {
                    setDraft(s);
                    setChatOpen(true);
                  }}
                >
                  {s}
                </button>
              ))}
            </div>
          )}
        </main>
      ) : (
        <div id="chat-panel" className="chat-panel">
          <div className="chat-panel-header">
            <span className="chat-panel-title">Conversation • {messages.length} messages</span>
            <button type="button" className="chat-close" onClick={() => setChatOpen(false)}>
              ✕ Close Chat
            </button>
          </div>

          <main className="chat" ref={chatRef} onScroll={handleChatScroll}>
            <MessageList
              messages={messages}
              thinking={status === "loading"}
              onSuggestion={handleSuggestion}
            />
            {error !== null && (
              <ErrorBanner message={error} onDismiss={() => setError(null)} />
            )}
            <div ref={bottomRef} />
          </main>

          {(voice.voiceError !== null || speechError !== null) && (
            <ErrorBanner
              message={voice.voiceError ?? speechError ?? ""}
              onDismiss={() => {
                voice.dismissError();
                dismissSpeechError();
              }}
            />
          )}

          <ChatInput
            draft={draft}
            onDraftChange={setDraft}
            onSend={sendMessage}
            disabled={status === "loading"}
            voiceSupported={voice.supported}
            voiceState={voice.voiceState}
            onMicPress={handleMicPress}
            onCancelVoice={handleCancelVoice}
          />
        </div>
      )}
    </div>
  );
}
