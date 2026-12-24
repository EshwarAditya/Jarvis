import type { UiMessage } from "../types/chat";
import { UserIcon } from "./icons";
import { MarkdownContent } from "./MarkdownContent";

interface MessageListProps {
  messages: UiMessage[];
  thinking: boolean;
  onSuggestion: (text: string) => void;
}

const SUGGESTIONS = [
  "What can you do?",
  "Explain black holes in simple terms.",
  "Help me plan a productive day.",
];

export function MessageList({ messages, thinking, onSuggestion }: MessageListProps) {
  if (messages.length === 0 && !thinking) {
    return (
      <div className="empty-state">
        <h2>TITAN</h2>
        <p>Your personal AI assistant. Type a message or press the mic to speak.</p>
        <div className="suggestions">
          {SUGGESTIONS.map((suggestion) => (
            <button key={suggestion} type="button" onClick={() => onSuggestion(suggestion)}>
              {suggestion}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="message-list">
      {messages.map((message) => (
        <MessageItem key={message.id} message={message} />
      ))}
      {thinking && <ThinkingRow />}
    </div>
  );
}

function MessageItem({ message }: { message: UiMessage }) {
  return (
    <article className={`message-row ${message.role}`}>
      <div className={`avatar ${message.role}`} aria-hidden="true">
        {message.role === "user" ? <UserIcon size={15} /> : <span>T</span>}
      </div>
      <div className="bubble-stack">
        <div className="bubble">
          <MarkdownContent content={message.content} role={message.role} />
        </div>
        <time>{formatTime(message.at)}</time>
      </div>
    </article>
  );
}

function ThinkingRow() {
  return (
    <article className="message-row assistant" aria-label="TITAN is thinking">
      <div className="avatar assistant" aria-hidden="true">
        <span>T</span>
      </div>
      <div className="bubble-stack">
        <div className="bubble thinking-bubble">
          <span />
          <span />
          <span />
        </div>
      </div>
    </article>
  );
}

function formatTime(at: number): string {
  return new Date(at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}
