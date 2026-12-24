import type { AssistantState } from "../types/chat";

const LABELS: Record<AssistantState, string> = {
  idle: "Ready",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking",
  error: "Error",
};

export function AssistantStatusChip({ state }: { state: AssistantState }) {
  return (
    <span className={`assistant-state state-${state}`} role="status">
      <span className="assistant-state-dot" />
      {LABELS[state]}
    </span>
  );
}
