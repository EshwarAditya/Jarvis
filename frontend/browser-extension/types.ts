/**
 * Types and schema definitions for TITAN MV3 Browser Extension & DOM Perception (SIH26171).
 *
 * Privacy Invariants:
 * 1. Raw sensitive field values (passwords, card numbers, tokens, OTPs) must NEVER enter the perception snapshot.
 * 2. Viewport-relative coordinates are strictly validated and clamped.
 * 3. Safe URLs omit query strings and fragments that could contain sensitive tokens.
 * 4. Zero external network transmission in this perception layer.
 */

import type { BoundingBox, SensitiveType } from "../src/lib/privacy/types.ts";

export type InteractiveElementType =
  | "button"
  | "input"
  | "textarea"
  | "select"
  | "option"
  | "link"
  | "checkbox"
  | "radio"
  | "submit"
  | "custom_interactive";

export interface ViewportState {
  viewportWidth: number;
  viewportHeight: number;
  devicePixelRatio: number;
  scrollX: number;
  scrollY: number;
}

export interface SafePageMetadata {
  pageTitle: string;
  origin: string;
  pathname: string;
  safeUrl: string; // origin + pathname (no sensitive query params or hashes)
}

export interface BrowserElement {
  id: string;
  tagName: string;
  role: string | null;
  type: string | null;
  elementCategory: InteractiveElementType;
  text: string; // Sanitized visible label or text
  ariaLabel: string | null;
  placeholder: string | null;
  name: string | null;
  valueState: string | null; // Safe state (e.g. "checked", "has_value", "empty") — NEVER raw secrets
  disabled: boolean;
  visible: boolean;
  interactive: boolean;
  boundingBox: BoundingBox;
  sensitive: boolean;
  sensitiveTypes: SensitiveType[];
}

export interface DOMRedactionRegion {
  box: BoundingBox;
  sensitiveTypes: SensitiveType[];
  source: "dom";
  targetElementId?: string;
  label?: string;
}

export interface BrowserPerceptionSnapshot {
  timestamp: string; // ISO-8601 UTC
  page: SafePageMetadata;
  viewport: ViewportState;
  elements: BrowserElement[];
  sensitiveRegions: DOMRedactionRegion[];
}
