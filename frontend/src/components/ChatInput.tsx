import { useEffect, useRef } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import type { VoiceState } from "../hooks/useVoiceInput";
import { CancelIcon, MicIcon, SendIcon, StopIcon } from "./icons";

interface ChatInputProps {
  draft: string;
  onDraftChange: (value: string) => void;
  onSend: (text: string) => void;
  disabled: boolean;
  voiceSupported: boolean;
  voiceState: VoiceState;
  onMicPress: () => void;
  onCancelVoice: () => void;
}

const MAX_TEXTAREA_HEIGHT = 132;

export function ChatInput({
  draft,
  onDraftChange,
  onSend,
  disabled,
  voiceSupported,
  voiceState,
  onMicPress,
  onCancelVoice,
}: ChatInputProps) {
  const isReady = voiceState === "ready";
  const isActivated = voiceState === "activated";
  const isSpeaking = voiceState === "speaking";
  const isDisabled = voiceState === "disabled";
  const isError = voiceState === "error";
  const isProcessing = voiceState === "processing";
  const busy = disabled || isProcessing || isSpeaking;
  const textAreaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const element = textAreaRef.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, MAX_TEXTAREA_HEIGHT)}px`;
  }, [draft]);

  const submitDraft = () => {
    const text = draft.trim();
    if (!text || busy) return;
    onSend(text);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    submitDraft();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    submitDraft();
  };

  return (
    <form className="chat-input" onSubmit={handleSubmit}>
      {voiceSupported && (
        <button
          type="button"
          className={`icon-button${
            isActivated
              ? " voice-listening"
              : isReady
                ? " voice-ready"
                : isError
                  ? " voice-error"
                  : isDisabled
                    ? " voice-disabled"
                    : ""
          }`}
          onClick={onMicPress}
          title={
            isActivated
              ? "Listening for command (click to cancel)"
              : isReady
                ? "Always-ready: Say 'Hey TITAN' (click to mute)"
                : isDisabled
                  ? "Microphone muted (click to enable always-ready)"
                  : isError
                    ? "Voice error (click to retry)"
                    : "Voice input"
          }
          aria-label={
            isActivated
              ? "Listening for command"
              : isReady
                ? "Ready for 'Hey TITAN'"
                : isDisabled
                  ? "Microphone disabled"
                  : "Voice input"
          }
        >
          {isActivated ? <StopIcon /> : <MicIcon />}
        </button>
      )}

      <textarea
        ref={textAreaRef}
        value={draft}
        onChange={(event) => onDraftChange(event.target.value)}
        onKeyDown={handleKeyDown}
        rows={1}
        placeholder={
          isActivated
            ? "Listening…"
            : isReady
              ? "Say 'Hey TITAN' or type a message..."
              : isSpeaking
                ? "Speaking…"
                : busy
                  ? "Thinking…"
                  : "Message TITAN... (Enter to send, Shift+Enter for a new line)"
        }
        disabled={disabled}
        aria-label="Message input"
        maxLength={8000}
      />

      {isActivated && (
        <button
          type="button"
          className="icon-button voice-cancel"
          onClick={onCancelVoice}
          title="Cancel listening"
          aria-label="Cancel listening"
        >
          <CancelIcon />
        </button>
      )}

      {!isActivated && (
        <button
          type="submit"
          className="send-button"
          disabled={busy || draft.trim().length === 0}
          title="Send message"
          aria-label="Send message"
        >
          <SendIcon />
        </button>
      )}
    </form>
  );
}
