import { useCallback, useEffect, useRef, useState } from "react";
import { browserTts, type TtsEngine } from "../lib/tts";

const STORAGE_KEY = "titan.voiceOutput";

function loadInitialPreference(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) !== "0";
  } catch {
    return true;
  }
}

function stripMarkdownForSpeech(text: string): string {
  // Detect if response is primarily code — don't read raw code aloud
  const hasCodeBlock = /```/.test(text);
  const codeBlockCount = (text.match(/```/g) || []).length / 2;

  let spoken = text;

  // Replace code fences with friendly placeholder
  if (hasCodeBlock) {
    // If there's a code block, summarize rather than reading code
    const codePlaceholder =
      codeBlockCount >= 1
        ? " I've displayed the code in chat."
        : " code block omitted. ";
    spoken = spoken.replace(/```[\s\S]*?```/g, codePlaceholder);
  }

  // Remove images ![alt](url) -> alt
  spoken = spoken.replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1");
  // Links [text](url) -> text
  spoken = spoken.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1");
  // Raw URLs — don't read verbosely
  spoken = spoken.replace(/https?:\/\/\S+/g, "");
  // Markdown headings, emphasis, blockquotes
  spoken = spoken.replace(/[*_#`>|]/g, "");
  // Horizontal rules
  spoken = spoken.replace(/-{3,}/g, "");
  // List markers at line start
  spoken = spoken.replace(/^\s*[-*+]\s+/gm, "");
  spoken = spoken.replace(/^\s*\d+\.\s+/gm, "");
  // Collapse whitespace
  spoken = spoken.replace(/\s+/g, " ").trim();

  // If after stripping we only have the code placeholder, ensure natural phrasing
  if (spoken === "I've displayed the code in chat." || spoken === "") {
    return spoken;
  }

  // For mixed text + code, ensure we don't have double placeholders
  spoken = spoken.replace(/(I've displayed the code in chat\.\s*){2,}/g, "I've displayed the code in chat. ");

  return spoken;
}

// Export for testing
export function __stripForTest(text: string): string {
  return stripMarkdownForSpeech(text);
}

export function useSpeechOutput(engine: TtsEngine = browserTts) {
  const [enabled, setEnabled] = useState<boolean>(loadInitialPreference);
  const [speaking, setSpeaking] = useState(false);
  const [paused, setPaused] = useState(false);
  const [speechError, setSpeechError] = useState<string | null>(null);
  const enabledRef = useRef(enabled);

  useEffect(() => {
    enabledRef.current = enabled;
  }, [enabled]);

  useEffect(() => {
    return () => engine.stop();
  }, [engine]);

  const stop = useCallback(() => {
    engine.stop();
    setSpeaking(false);
    setPaused(false);
  }, [engine]);

  const pause = useCallback(() => {
    if (!speaking || paused) return;
    engine.pause();
    setPaused(true);
  }, [engine, speaking, paused]);

  const resume = useCallback(() => {
    if (!speaking || !paused) return;
    engine.resume();
    setPaused(false);
  }, [engine, speaking, paused]);

  const say = useCallback(
    (text: string) => {
      if (!engine.supported || !enabledRef.current) return;
      const clean = stripMarkdownForSpeech(text);
      if (!clean) return;
      setSpeechError(null);
      engine.stop();
      setSpeaking(true);
      setPaused(false);
      engine.speak(clean, {
        onEnd: () => {
          setSpeaking(false);
          setPaused(false);
        },
        onError: (message) => {
          setSpeaking(false);
          setPaused(false);
          setSpeechError(message);
        },
      });
    },
    [engine],
  );

  const toggle = useCallback(() => {
    setEnabled((previous) => {
      const next = !previous;
      try {
        localStorage.setItem(STORAGE_KEY, next ? "1" : "0");
      } catch {
        /* storage unavailable */
      }
      if (!next) {
        engine.stop();
        setSpeaking(false);
      }
      return next;
    });
  }, [engine]);

  const dismissError = useCallback(() => setSpeechError(null), []);

  return {
    enabled,
    supported: engine.supported,
    speaking,
    isSpeaking: speaking,
    paused,
    speechError,
    speak: say,
    say,
    stop,
    pause,
    resume,
    toggle,
    dismissError,
  };
}