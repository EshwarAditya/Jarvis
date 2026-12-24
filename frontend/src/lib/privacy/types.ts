/**
 * Types and interfaces for the TITAN On-Device Privacy Firewall (SIH26171).
 *
 * Privacy Invariant:
 * RAW SENSITIVE DATA MUST NEVER BE REQUIRED BY THE SERVER FOR SANITIZATION.
 *
 * Flow:
 * RAW SCREEN / CONTEXT -> LOCAL DETECTION -> LOCAL REDACTION -> SANITIZED PAYLOAD -> SERVER
 */

export type SensitiveType =
  | "password"
  | "api_key"
  | "bearer_token"
  | "credit_card"
  | "email"
  | "phone"
  | "person"
  | "address"
  | "account_number"
  | "otp"
  | "secret"
  | "unknown";

export type DetectionSource = "regex" | "dom" | "ocr" | "vision";

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SensitiveMatch {
  type: SensitiveType;
  start: number;
  end: number;
  confidence: number;
  replacementToken: string;
  boundingBox?: BoundingBox;
  source: DetectionSource;
}

export interface TextSanitizationResult {
  sanitizedText: string;
  matches: SensitiveMatch[];
  detectedCount: number;
}

export interface ImageRedactionOptions {
  fillColor?: string; // Default "#000000" (blackout)
  mimeType?: string; // Default "image/png"
  quality?: number; // 0.0 to 1.0 (for lossy formats)
}

export interface RedactionRegion {
  box: BoundingBox;
  type?: SensitiveType;
  label?: string;
}

export interface ImageDimensions {
  width: number;
  height: number;
}

export interface VisualContextInput {
  text?: string;
  imageSource?: string; // Base64 or data URL
  dimensions?: ImageDimensions;
  sensitiveRegions?: RedactionRegion[];
}

export interface SanitizedVisualContext {
  sanitizedText: string;
  redactedImageDataUrl?: string;
  matches: SensitiveMatch[];
  appliedRegions: BoundingBox[];
}
