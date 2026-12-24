/**
 * Central sanitization coordinator for the TITAN Privacy Firewall.
 *
 * Coordinates:
 * - Text anonymization and stable token replacement
 * - Visual image redaction with bounding box masking
 * - Generic visual context abstraction ready for future DOM/OCR/ViT detectors
 */

import { detectSensitiveText } from "./detector.ts";
import { redactImage } from "./redactor.ts";
import type {
  SanitizedVisualContext,
  TextSanitizationResult,
  VisualContextInput,
} from "./types.ts";

/**
 * Sanitize a string by replacing all detected sensitive items with stable anonymized tokens.
 *
 * Example:
 * Input:  "Email me at user@example.com and use password SuperSecret123."
 * Output: "Email me at [EMAIL_001] and use password [PASSWORD_001]."
 *
 * Invariant: The original secret values NEVER appear in the sanitized text.
 */
export function sanitizeText(text: string): TextSanitizationResult {
  if (!text || typeof text !== "string") {
    return {
      sanitizedText: text || "",
      matches: [],
      detectedCount: 0,
    };
  }

  const matches = detectSensitiveText(text);
  if (matches.length === 0) {
    return {
      sanitizedText: text,
      matches: [],
      detectedCount: 0,
    };
  }

  // Replace matches from right to left (descending start offset) so earlier offsets remain intact
  const sortedDesc = [...matches].sort((a, b) => b.start - a.start);
  let result = text;

  for (const m of sortedDesc) {
    const before = result.slice(0, m.start);
    const after = result.slice(m.end);
    result = before + m.replacementToken + after;
  }

  return {
    sanitizedText: result,
    matches,
    detectedCount: matches.length,
  };
}

/**
 * Unified visual context sanitizer.
 * Accepts text, optional screenshot image, and optional bounding boxes from future DOM/OCR/ViT layers.
 *
 * Ensures all outbound context is completely sanitized locally before transport.
 */
export async function sanitizeVisualContext(
  input: VisualContextInput
): Promise<SanitizedVisualContext> {
  const textResult = input.text ? sanitizeText(input.text) : { sanitizedText: "", matches: [] };

  let redactedImageDataUrl: string | undefined = undefined;
  let appliedRegions: import("./types").BoundingBox[] = [];

  if (input.imageSource && input.sensitiveRegions && input.sensitiveRegions.length > 0) {
    const imageResult = await redactImage(input.imageSource, input.sensitiveRegions);
    redactedImageDataUrl = imageResult.redactedDataUrl;
    appliedRegions = imageResult.appliedBoxes;
  } else if (input.imageSource) {
    // If image is present but has no sensitive regions, preserve image as is
    redactedImageDataUrl = input.imageSource;
  }

  return {
    sanitizedText: textResult.sanitizedText,
    redactedImageDataUrl,
    matches: textResult.matches,
    appliedRegions,
  };
}
