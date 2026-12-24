/**
 * TITAN On-Device Privacy Firewall (SIH26171).
 * Phase 1: Client-Side Privacy Firewall & Visual Redactor.
 *
 * Principle:
 * "Observe locally, sanitize locally, reason remotely only when necessary."
 */

export * from "./types.ts";
export * from "./detector.ts";
export * from "./redactor.ts";
export * from "./sanitizer.ts";
export * from "./fixtures.ts";
