export interface TtsHandlers {
  onEnd?: () => void;
  onError?: (message: string) => void;
}

export interface TtsEngine {
  readonly name: string;
  readonly supported: boolean;
  readonly isSpeaking: boolean;
  speak(text: string, handlers?: TtsHandlers): void;
  stop(): void;
  pause(): void;
  resume(): void;
}

const MAX_CHUNK_LENGTH = 180;

export class BrowserSpeechSynthesisEngine implements TtsEngine {
  readonly name = "browser-speech-synthesis";
  private generation = 0;

  get supported(): boolean {
    return (
      typeof window !== "undefined" &&
      "speechSynthesis" in window &&
      "SpeechSynthesisUtterance" in window
    );
  }

  get isSpeaking(): boolean {
    try {
      return typeof window !== "undefined" && window.speechSynthesis?.speaking;
    } catch {
      return false;
    }
  }

  speak(text: string, handlers: TtsHandlers = {}): void {
    if (!this.supported) {
      handlers.onError?.("Speech output is not available in this browser.");
      return;
    }
    this.cancelCurrent();
    const generation = ++this.generation;
    const chunks = splitIntoChunks(text);
    let completed = 0;
    if (chunks.length === 0) {
      handlers.onEnd?.();
      return;
    }

    for (const chunk of chunks) {
      const utterance = new SpeechSynthesisUtterance(chunk);
      utterance.rate = 1;
      utterance.pitch = 1;
      utterance.volume = 1;
      utterance.onend = () => {
        if (generation !== this.generation) return;
        completed += 1;
        if (completed >= chunks.length) handlers.onEnd?.();
      };
      utterance.onerror = (event) => {
        if (generation !== this.generation) return;
        if (event.error === "interrupted" || event.error === "canceled") return;
        this.generation += 1;
        window.speechSynthesis.cancel();
        handlers.onError?.(`Speech output failed (${event.error}).`);
      };
      window.speechSynthesis.speak(utterance);
    }
  }

  stop(): void {
    this.cancelCurrent();
  }

  pause(): void {
    try {
      if (window.speechSynthesis?.speaking && !window.speechSynthesis.paused) {
        window.speechSynthesis.pause();
      }
    } catch {
      /* ignore */
    }
  }

  resume(): void {
    try {
      if (window.speechSynthesis?.paused) {
        window.speechSynthesis.resume();
      }
    } catch {
      /* ignore */
    }
  }

  private cancelCurrent(): void {
    this.generation += 1;
    try {
      window.speechSynthesis.cancel();
    } catch {
      /* speech synthesis unavailable */
    }
  }
}

export const browserTts: TtsEngine = new BrowserSpeechSynthesisEngine();

export function splitIntoChunks(text: string): string[] {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (normalized.length <= MAX_CHUNK_LENGTH) {
    return normalized ? [normalized] : [];
  }
  const sentences = normalized.split(/(?<=[.!?;:])\s+/);
  const chunks: string[] = [];
  let current = "";

  const pushCurrent = () => {
    if (current) chunks.push(current);
    current = "";
  };

  for (const sentence of sentences) {
    if ((current ? `${current} ${sentence}` : sentence).length <= MAX_CHUNK_LENGTH) {
      current = current ? `${current} ${sentence}` : sentence;
      continue;
    }
    pushCurrent();
    if (sentence.length <= MAX_CHUNK_LENGTH) {
      current = sentence;
      continue;
    }
    for (const word of sentence.split(" ")) {
      if ((current ? `${current} ${word}` : word).length > MAX_CHUNK_LENGTH) {
        pushCurrent();
        current = word;
      } else {
        current = current ? `${current} ${word}` : word;
      }
    }
  }
  pushCurrent();
  return chunks;
}
