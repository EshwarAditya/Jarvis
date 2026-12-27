import { useCallback, useEffect, useRef, useState } from "react";
import { useSpeechRecognition } from "./useSpeechRecognition";

export type VoiceState = "disabled" | "ready" | "activated" | "processing" | "speaking" | "error";

interface UseVoiceInputOptions {
  onFinalTranscript: (text: string) => void;
  onDiscard?: () => void;
  onInterrupt?: () => void;
  isSpeaking?: boolean;
  commandGraceSeconds?: number;
}

export const WAKE_PHRASE_REGEX = /^\s*(?:hey|hi|ok|okay|yo)[,\s.]+(?:titan|jarvis)\b[,\s.]*/i;
const INTERRUPT_PHRASE_REGEX = /^\s*(?:stop\s+talking|stop\s+speaking|stop|be\s+quiet|quiet|silence|wait|hold\s+on|pause|cancel|never\s+mind|that's\s+enough)\b[,\s.]*/i;

/**
 * High-Level Voice Input Hook implementing Phase 7K.3:
 * Interruptible Speech & Barge-In Control.
 *
 * States:
 * - disabled: User explicitly toggled off mic.
 * - ready: Continuous background listening for "Hey TITAN".
 * - activated: Wake word or interrupt detected; listening for command.
 * - processing: Command submitted to backend.
 * - speaking: TITAN is speaking via TTS; listens specifically for interrupt/barge-in commands.
 * - error: Microphone permission or speech recognition failure.
 */
export function useVoiceInput({
  onFinalTranscript,
  onDiscard,
  onInterrupt,
  isSpeaking = false,
  commandGraceSeconds = 4.0,
}: UseVoiceInputOptions) {
  const speech = useSpeechRecognition();
  const [voiceState, setVoiceState] = useState<VoiceState>("ready");
  const [interimText, setInterimText] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);

  const onFinalRef = useRef(onFinalTranscript);
  const onDiscardRef = useRef(onDiscard);
  const onInterruptRef = useRef(onInterrupt);
  const submittedRef = useRef(false);
  const restartTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const commandTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const stateRef = useRef<VoiceState>(voiceState);
  stateRef.current = voiceState;

  useEffect(() => {
    onFinalRef.current = onFinalTranscript;
  }, [onFinalTranscript]);
  useEffect(() => {
    onDiscardRef.current = onDiscard;
  }, [onDiscard]);
  useEffect(() => {
    onInterruptRef.current = onInterrupt;
  }, [onInterrupt]);

  const clearTimers = useCallback(() => {
    if (restartTimerRef.current) {
      clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
    if (commandTimerRef.current) {
      clearTimeout(commandTimerRef.current);
      commandTimerRef.current = null;
    }
  }, []);

  // Update voiceState based on isSpeaking
  useEffect(() => {
    if (isSpeaking) {
      if (voiceState !== "disabled" && voiceState !== "error" && voiceState !== "activated") {
        setVoiceState("speaking");
      }
    } else {
      if (voiceState === "speaking") {
        setVoiceState("ready");
      }
    }
  }, [isSpeaking, voiceState]);

  // Initial Auto-Start: Always-Ready initialization
  useEffect(() => {
    if (speech.isSupported && (voiceState === "ready" || voiceState === "speaking") && !speech.isListening) {
      speech.startListening();
    }
  }, [speech.isSupported, voiceState, speech.isListening, speech]);

  // Automatic Restart Mechanism with Debounce
  useEffect(() => {
    if (
      speech.isSupported &&
      (voiceState === "ready" || voiceState === "activated" || voiceState === "speaking") &&
      !speech.isListening &&
      !speech.error
    ) {
      if (!restartTimerRef.current) {
        restartTimerRef.current = setTimeout(() => {
          restartTimerRef.current = null;
          if (stateRef.current === "ready" || stateRef.current === "activated" || stateRef.current === "speaking") {
            speech.startListening();
          }
        }, 300);
      }
    }
    return () => {
      if (restartTimerRef.current) {
        clearTimeout(restartTimerRef.current);
        restartTimerRef.current = null;
      }
    };
  }, [speech.isSupported, speech.isListening, voiceState, speech.error, speech]);

  // Handle Speech Recognition Updates & Barge-in / Interrupt
  useEffect(() => {
    if (speech.isListening) {
      setVoiceError(null);
      const combined = [speech.transcript, speech.interimTranscript].filter(Boolean).join(" ").trim();

      // 1. Barge-In / Interrupt while TITAN is speaking
      if (isSpeaking || voiceState === "speaking") {
        if (INTERRUPT_PHRASE_REGEX.test(combined) || WAKE_PHRASE_REGEX.test(combined)) {
          clearTimers();
          // Immediately stop speech output
          onInterruptRef.current?.();
          setVoiceState("activated");

          const remainder = combined
            .replace(WAKE_PHRASE_REGEX, "")
            .replace(INTERRUPT_PHRASE_REGEX, "")
            .replace(/^and\s+/i, "")
            .trim();

          setInterimText(remainder);

          if (remainder) {
            // Barge-in with command (e.g. "Stop, open Chrome")
            commandTimerRef.current = setTimeout(() => {
              if (stateRef.current === "activated") {
                submittedRef.current = true;
                setVoiceState("processing");
                onFinalRef.current(remainder);
              }
            }, 800);
          } else {
            // Just "stop" -> wait for subsequent command
            commandTimerRef.current = setTimeout(() => {
              if (stateRef.current === "activated") {
                setVoiceState("ready");
                setInterimText("");
              }
            }, commandGraceSeconds * 1000);
          }
          return;
        }
        // If speaking and utterance is not an interrupt, ignore echo
        return;
      }

      // 2. Normal Ready listening (Wake Word)
      if (voiceState === "ready") {
        if (WAKE_PHRASE_REGEX.test(combined)) {
          clearTimers();
          setVoiceState("activated");
          const remainder = combined.replace(WAKE_PHRASE_REGEX, "").trim();
          setInterimText(remainder);

          if (remainder) {
            // Same-utterance command! Submit with short debounce
            commandTimerRef.current = setTimeout(() => {
              if (stateRef.current === "activated") {
                submittedRef.current = true;
                setVoiceState("processing");
                onFinalRef.current(remainder);
              }
            }, 800);
          } else {
            // Wake word alone -> start grace window
            commandTimerRef.current = setTimeout(() => {
              if (stateRef.current === "activated") {
                setVoiceState("ready");
                setInterimText("");
              }
            }, commandGraceSeconds * 1000);
          }
        }
      } else if (voiceState === "activated") {
        const cleaned = combined
          .replace(WAKE_PHRASE_REGEX, "")
          .replace(INTERRUPT_PHRASE_REGEX, "")
          .replace(/^and\s+/i, "")
          .trim();
        setInterimText(cleaned);

        if (cleaned) {
          clearTimers();
          commandTimerRef.current = setTimeout(() => {
            if (stateRef.current === "activated") {
              submittedRef.current = true;
              setVoiceState("processing");
              onFinalRef.current(cleaned);
            }
          }, 900);
        }
      }
    }

    if (speech.error) {
      setVoiceError(speech.error);
      setVoiceState("error");
    }
  }, [speech.isListening, speech.transcript, speech.interimTranscript, speech.error, voiceState, isSpeaking, clearTimers, commandGraceSeconds]);

  const toggleVoice = useCallback(() => {
    clearTimers();
    if (voiceState === "disabled") {
      setVoiceState("ready");
      setVoiceError(null);
      speech.startListening();
    } else {
      setVoiceState("disabled");
      setInterimText("");
      speech.cancelListening();
    }
  }, [voiceState, clearTimers, speech]);

  const cancel = useCallback(() => {
    clearTimers();
    setInterimText("");
    if (voiceState === "activated") {
      setVoiceState("ready");
      onDiscardRef.current?.();
    } else if (voiceState === "disabled") {
      // stay disabled
    } else {
      setVoiceState("ready");
    }
  }, [clearTimers, voiceState]);

  const markDone = useCallback(() => {
    clearTimers();
    submittedRef.current = false;
    setVoiceState("ready");
    setInterimText("");
    speech.reset();
  }, [clearTimers, speech]);

  const dismissError = useCallback(() => {
    clearTimers();
    setVoiceError(null);
    speech.reset();
    setVoiceState("ready");
  }, [clearTimers, speech]);

  return {
    voiceState,
    interimText,
    voiceError,
    supported: speech.isSupported,
    toggleVoice,
    cancel,
    markDone,
    dismissError,
  };
}
