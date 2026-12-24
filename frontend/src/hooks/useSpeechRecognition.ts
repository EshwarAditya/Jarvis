import { useCallback, useEffect, useRef, useState } from "react";

export interface UseSpeechRecognitionReturn {
  /** Final transcript after recognition ends */
  transcript: string;
  /** Interim transcript while listening */
  interimTranscript: string;
  /** True while microphone is active */
  isListening: boolean;
  /** Whether browser supports SpeechRecognition */
  isSupported: boolean;
  /** User-friendly error, null if none */
  error: string | null;
  /** Start listening — requests mic permission if needed */
  startListening: () => void;
  /** Stop listening and submit final transcript */
  stopListening: () => void;
  /** Cancel listening without submitting */
  cancelListening: () => void;
  /** Clear error and reset transcripts */
  reset: () => void;
}

type SpeechRecognitionLike = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  abort: () => void;
  onresult: ((event: { resultIndex: number; results: any }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
};

function getRecognitionCtor(): (new () => SpeechRecognitionLike) | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

/**
 * Clean, replaceable speech-recognition abstraction.
 * Uses Web Speech API where available. No heavy STT service.
 * Designed to be swapped later with a better provider.
 */
export function useSpeechRecognition(): UseSpeechRecognitionReturn {
  const [transcript, setTranscript] = useState("");
  const [interimTranscript, setInterimTranscript] = useState("");
  const [isListening, setIsListening] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const finalRef = useRef("");

  const isSupported = getRecognitionCtor() !== null;

  const reset = useCallback(() => {
    setError(null);
    setTranscript("");
    setInterimTranscript("");
    finalRef.current = "";
  }, []);

  // Cleanup on unmount — avoid leaks
  useEffect(() => {
    return () => {
      try {
        recognitionRef.current?.abort();
      } catch {
        /* ignore */
      }
      recognitionRef.current = null;
    };
  }, []);

  const startListening = useCallback(() => {
    const Ctor = getRecognitionCtor();
    if (!Ctor) {
      setError("This browser does not support voice input. Try Chrome or Edge.");
      return;
    }
    if (isListening) return;

    const rec = new Ctor();
    rec.lang = navigator.language || "en-US";
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    finalRef.current = "";
    setTranscript("");
    setInterimTranscript("");
    setError(null);

    rec.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const alt = res[0];
        if (res.isFinal) finalRef.current += alt.transcript;
        else interim += alt.transcript;
      }
      // Throttle updates: only set when changed, not high-frequency
      const combined = (finalRef.current + (interim ? ` ${interim}` : "")).trim();
      // Batch interim and final together to avoid double renders
      setInterimTranscript(interim.trim());
      // Transcript is final + interim for display, but final is stored separately
      // We expose transcript as final only, interim as interim
      if (finalRef.current) setTranscript(finalRef.current.trim());
      // If only interim, keep transcript empty until final
      // For UI transcript display we combine in component
      if (combined && !finalRef.current) {
        // still interim, don't set transcript yet
      }
    };

    rec.onerror = (event) => {
      switch (event.error) {
        case "no-speech":
        case "aborted":
          // not an error for user, just stop
          break;
        case "not-allowed":
        case "service-not-allowed":
          setError("Microphone access was denied. Allow mic access and try again.");
          break;
        case "audio-capture":
          setError("Microphone unavailable. Check your device.");
          break;
        case "network":
          setError("Speech recognition service could not be reached.");
          break;
        default:
          setError(`Voice recognition failed (${event.error}).`);
      }
    };

    rec.onend = () => {
      recognitionRef.current = null;
      setIsListening(false);
      const final = finalRef.current.trim();
      if (final) setTranscript(final);
      setInterimTranscript("");
    };

    recognitionRef.current = rec;
    try {
      rec.start();
      setIsListening(true);
      setError(null);
    } catch {
      recognitionRef.current = null;
      setIsListening(false);
      setError("Could not start the microphone.");
    }
  }, [isListening]);

  const stopListening = useCallback(() => {
    const rec = recognitionRef.current;
    if (!isListening || !rec) return;
    try {
      rec.stop();
    } catch {
      // onend will fire and clean up
    }
  }, [isListening]);

  const cancelListening = useCallback(() => {
    const rec = recognitionRef.current;
    finalRef.current = "";
    setTranscript("");
    setInterimTranscript("");
    setError(null);
    setIsListening(false);
    try {
      rec?.abort();
    } catch {
      /* ignore */
    }
    recognitionRef.current = null;
  }, []);

  return {
    transcript,
    interimTranscript,
    isListening,
    isSupported,
    error,
    startListening,
    stopListening,
    cancelListening,
    reset,
  };
}
