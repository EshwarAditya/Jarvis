export type Role = "system" | "user" | "assistant";

export interface ChatMessage {
  role: Exclude<Role, "system">;
  content: string;
}

export interface UiMessage extends ChatMessage {
  id: string;
  at: number;
}

export interface ChatRequest {
  message: string;
  conversation_id?: string | null;
  model?: string | null;
}

export interface ChatResponse {
  reply: string;
  model: string;
  provider: string;
  conversation_id: string;
  created_at: string;
}

export interface ClearConversationResponse {
  cleared: boolean;
  conversation_id: string;
}

export type ChatStatus = "idle" | "loading" | "error";

export type AssistantState = "idle" | "listening" | "thinking" | "speaking" | "error";
