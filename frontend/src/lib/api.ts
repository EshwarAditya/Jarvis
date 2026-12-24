import type { ChatRequest, ChatResponse } from "../types/chat";

const BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ||
  "http://localhost:8000";
const REQUEST_TIMEOUT_MS = 65_000;

async function parseJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

async function describeFailure(response: Response): Promise<string> {
  const payload = (await parseJson(response)) as { detail?: unknown } | null;
  const detail = payload?.detail;
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((entry) => (entry as { msg?: string }).msg)
      .filter((msg): msg is string => Boolean(msg));
    if (parts.length > 0) return parts.join("; ");
  }
  return `Request failed with status ${response.status}.`;
}

export interface VisionAnalysisResponse {
  success: boolean;
  summary: string;
  elements: Array<{
    type: string;
    label: string;
    box?: { x: number; y: number; width: number; height: number };
    confidence: number;
  }>;
  extracted_text: string[];
  error?: string | null;
}

export async function sendChat(
  message: string,
  conversationId: string | null,
): Promise<ChatResponse> {
  const body: ChatRequest = { message, conversation_id: conversationId };
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  let response: Response;
  try {
    response = await fetch(`${BASE_URL}/api/v1/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("TITAN took too long to respond. Please try again.");
    }
    throw new Error(`Cannot reach the TITAN backend at ${BASE_URL}. Is it running?`);
  } finally {
    window.clearTimeout(timer);
  }

  if (!response.ok) {
    throw new Error(await describeFailure(response));
  }
  return (await response.json()) as ChatResponse;
}

export async function analyzeVision(
  imageData: string,
  prompt?: string,
): Promise<VisionAnalysisResponse> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  let response: Response;
  try {
    response = await fetch(`${BASE_URL}/api/v1/vision/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_data: imageData, prompt: prompt ?? "" }),
      signal: controller.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("Vision analysis took too long. Please try again.");
    }
    throw new Error(`Cannot reach the TITAN backend at ${BASE_URL}. Is it running?`);
  } finally {
    window.clearTimeout(timer);
  }

  if (!response.ok) {
    throw new Error(await describeFailure(response));
  }
  return (await response.json()) as VisionAnalysisResponse;
}

export async function clearConversation(conversationId: string): Promise<void> {
  let response: Response;
  try {
    response = await fetch(
      `${BASE_URL}/api/v1/conversations/${encodeURIComponent(conversationId)}/clear`,
      { method: "POST" },
    );
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new Error(`Cannot reach the TITAN backend at ${BASE_URL}. Is it running?`);
  }
  if (response.status === 404) return;
  if (!response.ok) {
    throw new Error(await describeFailure(response));
  }
}

export async function checkHealth(): Promise<void> {
  const response = await fetch(`${BASE_URL}/api/v1/health`);
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}.`);
  }
}
