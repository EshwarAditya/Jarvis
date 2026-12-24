/**
 * Deterministic, on-device regex detection engine for the TITAN Privacy Firewall.
 *
 * Security Invariants:
 * 1. Zero network calls, telemetry, or external API interaction.
 * 2. Never logs or outputs the detected raw sensitive content.
 * 3. Diagnostic reports only expose type, confidence, and position offsets.
 */

import type { SensitiveMatch, SensitiveType } from "./types.ts";

interface PatternRule {
  type: SensitiveType;
  regex: RegExp;
  confidence: number;
  captureGroup?: number; // 0 for full match, 1 for captured secret value
  validator?: (matchText: string, fullMatch: string) => boolean;
}

/**
 * Validate card numbers using Luhn checksum algorithm or card format.
 */
function isValidCardFormat(numStr: string): boolean {
  const digits = numStr.replace(/\D/g, "");
  if (digits.length < 13 || digits.length > 19) return false;

  // Perform Luhn check
  let sum = 0;
  let alternate = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let n = parseInt(digits[i], 10);
    if (alternate) {
      n *= 2;
      if (n > 9) n = n - 9;
    }
    sum += n;
    alternate = !alternate;
  }
  // If passes Luhn, high certainty
  if (sum % 10 === 0) return true;
  // If digits format is standard 16 or 15 digits
  return digits.length === 15 || digits.length === 16;
}

/**
 * Filter out IP addresses and semantic version strings from phone matches.
 */
function isValidPhone(text: string): boolean {
  const cleaned = text.trim();
  // Reject IP addresses (e.g. 192.168.1.1 or 127.0.0.1)
  if (/^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(cleaned)) {
    return false;
  }
  // Reject semantic version strings (e.g. 1.0.0 or v2.4.1)
  if (/^v?\d+\.\d+(\.\d+)?$/.test(cleaned)) {
    return false;
  }
  // Count total digits
  const digitCount = (cleaned.match(/\d/g) || []).length;
  return digitCount >= 7 && digitCount <= 15;
}

const COMMON_PASSWORD_FOLLOW_WORDS = new Set([
  "policy",
  "reset",
  "manager",
  "protection",
  "generator",
  "rules",
  "strength",
  "requirements",
  "requirement",
  "settings",
  "guidelines",
  "change",
  "field",
  "input",
  "box",
  "form",
  "screen",
  "prompt",
  "dialog",
  "file",
  "text",
  "hash",
  "salt",
  "type",
  "confirmation",
  "creation",
  "entry",
  "check",
  "is",
  "the",
  "a",
  "of",
  "and",
  "or",
  "to",
  "in",
  "for",
  "with",
  "your",
  "my",
  "our",
  "their",
]);

/**
 * Safe client-side detection rules ported and refined from backend/app/tools/safety.py.
 */
const DETECTION_RULES: PatternRule[] = [
  // 1. Password assignments and key-value declarations
  {
    type: "password",
    regex: /(?:password|passwd|pwd)[\s:=]+([^\s,;'"<>]+)/gi,
    confidence: 0.95,
    captureGroup: 1,
    validator: (secret, fullMatch) => {
      const cleaned = secret.replace(/[.,!?:;]+$/, "").toLowerCase();
      if (cleaned.length < 3) return false;
      // If no explicit separator like ':' or '=', ensure it's not a common English noun following 'password'
      if (!fullMatch.includes(":") && !fullMatch.includes("=")) {
        if (COMMON_PASSWORD_FOLLOW_WORDS.has(cleaned)) {
          return false;
        }
      }
      return true;
    },
  },
  // 2. Bearer tokens
  {
    type: "bearer_token",
    regex: /(?:bearer\s+)([a-zA-Z0-9_\-\.]{16,})/gi,
    confidence: 0.98,
    captureGroup: 1,
  },
  // 3. API keys and secret assignments
  {
    type: "api_key",
    regex: /(?:api[_-]?key|secret[_-]?key|token|secret)[\s:=]+([a-zA-Z0-9_\-\.]{16,})/gi,
    confidence: 0.95,
    captureGroup: 1,
  },
  // 4. Common token prefixes (e.g. sk-..., ghp_...)
  {
    type: "api_key",
    regex: /\b(sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{30,})\b/g,
    confidence: 0.98,
    captureGroup: 0,
  },
  // 5. Payment Cards (15-16 raw digits or 4x4 separated)
  {
    type: "credit_card",
    regex: /\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{15,16}\b/g,
    confidence: 0.92,
    captureGroup: 0,
    validator: (text) => isValidCardFormat(text),
  },
  // 6. Email addresses
  {
    type: "email",
    regex: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g,
    confidence: 0.99,
    captureGroup: 0,
  },
  // 7. Phone numbers (conservative patterns with formatting: 7 or 10 digits with optional country code)
  {
    type: "phone",
    regex: /(?:\+\d{1,3}[-.\s]?)?(?:(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})|(?:\d{3}[-.\s]?\d{4}))\b/g,
    confidence: 0.88,
    captureGroup: 0,
    validator: (text) => isValidPhone(text),
  },
];

/**
 * Token prefix map for standardized anonymization identifiers.
 */
const TOKEN_PREFIX_MAP: Record<SensitiveType, string> = {
  password: "PASSWORD",
  api_key: "TOKEN",
  bearer_token: "TOKEN",
  secret: "SECRET",
  credit_card: "CARD",
  email: "EMAIL",
  phone: "PHONE",
  person: "PERSON",
  address: "ADDRESS",
  account_number: "ACCOUNT",
  otp: "OTP",
  unknown: "SENSITIVE",
};

/**
 * Detect sensitive text entries in a given string deterministically without network calls.
 * Never logs or exposes raw secrets in outputs.
 */
export function detectSensitiveText(text: string): SensitiveMatch[] {
  if (!text || typeof text !== "string") {
    return [];
  }

  const rawMatches: Array<{
    type: SensitiveType;
    start: number;
    end: number;
    confidence: number;
  }> = [];

  for (const rule of DETECTION_RULES) {
    // Reset RegExp cursor
    rule.regex.lastIndex = 0;
    let match: RegExpExecArray | null;

    while ((match = rule.regex.exec(text)) !== null) {
      const fullMatch = match[0];
      const captureIdx = rule.captureGroup ?? 0;
      const rawTargetText = match[captureIdx] || fullMatch;
      let targetText = rawTargetText;

      // Strip trailing sentence punctuation from secret values
      if (rule.type === "password" || rule.type === "api_key" || rule.type === "bearer_token") {
        targetText = rawTargetText.replace(/[.,!?:;]+$/, "");
      }
      if (!targetText) continue;

      // Calculate exact start and end offset of the target secret
      let startOffset = match.index;
      if (captureIdx > 0 && match[captureIdx]) {
        const relativeOffset = fullMatch.indexOf(targetText);
        if (relativeOffset !== -1) {
          startOffset = match.index + relativeOffset;
        }
      }
      const endOffset = startOffset + targetText.length;

      // Run optional validator
      if (rule.validator && !rule.validator(targetText, fullMatch)) {
        continue;
      }

      rawMatches.push({
        type: rule.type,
        start: startOffset,
        end: endOffset,
        confidence: rule.confidence,
      });

      // Prevent zero-length regex infinite loops
      if (match.index === rule.regex.lastIndex) {
        rule.regex.lastIndex++;
      }
    }
  }

  // Sort matches by start offset ascending, then by length descending
  rawMatches.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));

  // Resolve overlaps: keep highest confidence or earlier non-overlapping span
  const nonOverlapping: Array<{
    type: SensitiveType;
    start: number;
    end: number;
    confidence: number;
  }> = [];

  let lastEnd = -1;
  for (const m of rawMatches) {
    if (m.start >= lastEnd) {
      nonOverlapping.push(m);
      lastEnd = m.end;
    }
  }

  // Assign stable replacement tokens per type (e.g. [PASSWORD_001], [EMAIL_001])
  const typeCounters: Partial<Record<SensitiveType, number>> = {};
  const finalMatches: SensitiveMatch[] = [];

  for (const item of nonOverlapping) {
    const currentCount = (typeCounters[item.type] || 0) + 1;
    typeCounters[item.type] = currentCount;
    const prefix = TOKEN_PREFIX_MAP[item.type] || "SENSITIVE";
    const padded = String(currentCount).padStart(3, "0");
    const replacementToken = `[${prefix}_${padded}]`;

    finalMatches.push({
      type: item.type,
      start: item.start,
      end: item.end,
      confidence: item.confidence,
      replacementToken,
      source: "regex",
    });
  }

  return finalMatches;
}
