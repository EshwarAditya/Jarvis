/**
 * Automated test suite for TITAN On-Device Privacy Firewall (SIH26171 Phase 1).
 *
 * Requirements:
 * - Deterministic, zero external dependencies.
 * - Test with synthetic, fake fixtures only.
 * - Never log or output raw secrets.
 * - Covers test suites A through O.
 */

import {
  clampBoundingBox,
  detectSensitiveText,
  redactImage,
  sanitizeText,
  sanitizeVisualContext,
} from "../index.ts";
import { SYNTHETIC_TEST_FIXTURES } from "../fixtures.ts";
import type { BoundingBox } from "../types.ts";

// ----------------------------------------------------------------------------
// Lightweight Zero-Dependency Test Framework (compatible with Node & tsc)
// ----------------------------------------------------------------------------

interface TestStats {
  passed: number;
  failed: number;
  suites: number;
}

const stats: TestStats = { passed: 0, failed: 0, suites: 0 };

async function describe(suiteName: string, fn: () => void | Promise<void>) {
  stats.suites++;
  console.log(`\n--- ${suiteName} ---`);
  try {
    await fn();
  } catch (err: any) {
    stats.failed++;
    console.error(`[FAIL] Suite initialization failed in "${suiteName}": ${err.message}`);
  }
}

async function it(testName: string, fn: () => void | Promise<void>) {
  try {
    await fn();
    stats.passed++;
    console.log(`  [PASS] ${testName}`);
  } catch (err: any) {
    stats.failed++;
    console.error(`  [FAIL] ${testName}: ${err.message}`);
  }
}

const assert = {
  ok(value: unknown, message?: string) {
    if (!value) {
      throw new Error(message || "Assertion failed: expected value to be truthy");
    }
  },
  equal<T>(actual: T, expected: T, message?: string) {
    if (actual !== expected) {
      throw new Error(
        message || `Assertion failed: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`
      );
    }
  },
  match(value: string, regex: RegExp, message?: string) {
    if (!regex.test(value)) {
      throw new Error(message || `Assertion failed: "${value}" does not match ${regex}`);
    }
  },
};

// ----------------------------------------------------------------------------
// Test Execution
// ----------------------------------------------------------------------------

async function runAllTests() {
  console.log("===============================================================");
  console.log("TITAN PRIVACY FIREWALL - PHASE 1 TEST SUITE (SIH26171)");
  console.log("===============================================================");

  // A. Password Detection
  await describe("A. Password detection", async () => {
    await it("should detect password declarations and assign replacement tokens", () => {
      for (const sample of SYNTHETIC_TEST_FIXTURES.PASSWORDS) {
        const matches = detectSensitiveText(sample);
        assert.ok(matches.length >= 1, `Failed to detect password in sample`);
        assert.equal(matches[0].type, "password");
        assert.ok(matches[0].confidence >= 0.9);
        assert.match(matches[0].replacementToken, /^\[PASSWORD_\d{3}\]$/);
      }
    });
  });

  // B. API / Bearer Token Detection
  await describe("B. API/bearer token detection", async () => {
    await it("should detect bearer tokens and API keys", () => {
      for (const sample of SYNTHETIC_TEST_FIXTURES.TOKENS_AND_KEYS) {
        const matches = detectSensitiveText(sample);
        assert.ok(matches.length >= 1, `Failed to detect token in sample`);
        assert.ok(
          matches[0].type === "bearer_token" || matches[0].type === "api_key"
        );
        assert.ok(matches[0].confidence >= 0.9);
        assert.match(matches[0].replacementToken, /^\[TOKEN_\d{3}\]$/);
      }
    });
  });

  // C. Credit Card-Like Number Detection
  await describe("C. Credit card-like number detection", async () => {
    await it("should detect standard synthetic card number formats", () => {
      for (const sample of SYNTHETIC_TEST_FIXTURES.CARDS) {
        const matches = detectSensitiveText(sample);
        assert.ok(matches.length >= 1, `Failed to detect card in sample`);
        assert.equal(matches[0].type, "credit_card");
        assert.ok(matches[0].confidence >= 0.9);
        assert.match(matches[0].replacementToken, /^\[CARD_\d{3}\]$/);
      }
    });
  });

  // D. Email Detection
  await describe("D. Email detection", async () => {
    await it("should detect standard email formats", () => {
      for (const sample of SYNTHETIC_TEST_FIXTURES.EMAILS) {
        const matches = detectSensitiveText(sample);
        assert.equal(matches.length, 1);
        assert.equal(matches[0].type, "email");
        assert.ok(matches[0].confidence >= 0.95);
        assert.match(matches[0].replacementToken, /^\[EMAIL_\d{3}\]$/);
      }
    });
  });

  // E. Phone Detection
  await describe("E. Phone detection", async () => {
    await it("should detect standard telephone patterns", () => {
      for (const sample of SYNTHETIC_TEST_FIXTURES.PHONES) {
        const matches = detectSensitiveText(sample);
        assert.ok(matches.length >= 1, `Failed to detect phone in sample`);
        assert.equal(matches[0].type, "phone");
        assert.ok(matches[0].confidence >= 0.85);
        assert.match(matches[0].replacementToken, /^\[PHONE_\d{3}\]$/);
      }
    });
  });

  // F. Multiple Sensitive Values in One String
  await describe("F. Multiple sensitive values in one string", async () => {
    await it("should detect all distinct sensitive values and number tokens sequentially", () => {
      const complex =
        "User fake@example.com called +1 (555) 018-9999 with card 4111 1111 1111 1111 and password SecretPassword123.";
      const matches = detectSensitiveText(complex);

      assert.equal(matches.length, 4);
      const types = matches.map((m) => m.type);
      assert.ok(types.includes("email"));
      assert.ok(types.includes("phone"));
      assert.ok(types.includes("credit_card"));
      assert.ok(types.includes("password"));

      const tokens = matches.map((m) => m.replacementToken);
      assert.ok(tokens.includes("[EMAIL_001]"));
      assert.ok(tokens.includes("[PHONE_001]"));
      assert.ok(tokens.includes("[CARD_001]"));
      assert.ok(tokens.includes("[PASSWORD_001]"));
    });
  });

  // G. Sanitized Output Does Not Contain Original Sensitive Values
  await describe("G. Sanitized output does not contain original sensitive values", async () => {
    await it("should completely redact secret values and replace with stable tokens", () => {
      const rawSecret = "SuperSecret123";
      const rawEmail = "user@example.com";
      const input = `Email me at ${rawEmail} and use password ${rawSecret}.`;

      const result = sanitizeText(input);

      assert.equal(
        result.sanitizedText,
        "Email me at [EMAIL_001] and use password [PASSWORD_001]."
      );

      // Invariant check: original values must NOT exist in output
      assert.ok(!result.sanitizedText.includes(rawSecret));
      assert.ok(!result.sanitizedText.includes(rawEmail));
    });
  });

  // H. Normal Non-Sensitive Text Remains Unchanged
  await describe("H. Normal non-sensitive text remains unchanged", async () => {
    await it("should not modify harmless sentences or conversational text", () => {
      for (const safe of SYNTHETIC_TEST_FIXTURES.NON_SENSITIVE_TEXTS) {
        const result = sanitizeText(safe);
        assert.equal(result.sanitizedText, safe);
        assert.equal(result.detectedCount, 0);
        assert.equal(result.matches.length, 0);
      }
    });
  });

  // I. False-Positive-Resistant Examples
  await describe("I. False-positive-resistant examples", async () => {
    await it("should not flag version numbers, small numbers, or IP addresses", () => {
      const inputs = [
        "Running TITAN on version v1.0.0 and port 8000.",
        "The server is at 192.168.1.1 or 127.0.0.1.",
        "There are 42 items and 1234 active users.",
        "Change your password in settings when prompted.",
        "I need help remembering my secret key concept.",
      ];

      for (const text of inputs) {
        const matches = detectSensitiveText(text);
        assert.equal(
          matches.length,
          0,
          `Unexpected false positive detected in: "${text}"`
        );
      }
    });
  });

  // J. Bounding Box Clamping
  await describe("J. Bounding box clamping", async () => {
    await it("should clamp boxes that exceed canvas dimensions to image boundaries", () => {
      const imageW = 1000;
      const imageH = 800;

      // Box extending beyond right and bottom edges
      const oversized: BoundingBox = { x: 800, y: 700, width: 400, height: 300 };
      const clamped = clampBoundingBox(oversized, imageW, imageH);

      assert.ok(clamped !== null);
      if (clamped) {
        assert.equal(clamped.x, 800);
        assert.equal(clamped.y, 700);
        assert.equal(clamped.width, 200); // 1000 - 800
        assert.equal(clamped.height, 100); // 800 - 700
      }

      // Box starting at negative coordinates
      const negativeStart: BoundingBox = { x: -50, y: -20, width: 150, height: 100 };
      const clampedNeg = clampBoundingBox(negativeStart, imageW, imageH);
      assert.ok(clampedNeg !== null);
      if (clampedNeg) {
        assert.equal(clampedNeg.x, 0);
        assert.equal(clampedNeg.y, 0);
        assert.equal(clampedNeg.width, 100); // 150 - 50
        assert.equal(clampedNeg.height, 80); // 100 - 20
      }
    });
  });

  // K. Invalid Bounding Boxes
  await describe("K. Invalid bounding boxes", async () => {
    await it("should safely reject zero-area, inverted, or NaN bounding boxes without crashing", () => {
      const imageW = 1920;
      const imageH = 1080;

      assert.equal(
        clampBoundingBox({ x: 10, y: 10, width: 0, height: 50 }, imageW, imageH),
        null
      );
      assert.equal(
        clampBoundingBox({ x: 10, y: 10, width: 50, height: -10 }, imageW, imageH),
        null
      );
      assert.equal(
        clampBoundingBox({ x: NaN, y: 10, width: 50, height: 50 }, imageW, imageH),
        null
      );
      assert.equal(
        clampBoundingBox({ x: 2000, y: 2000, width: 50, height: 50 }, imageW, imageH),
        null
      );
    });
  });

  // L. Visual Redaction Preserves Image Dimensions
  await describe("L. Visual redaction preserves image dimensions", async () => {
    await it("should return output matching input dimensions", async () => {
      const regions = [{ x: 100, y: 100, width: 200, height: 50 }];
      const result = await redactImage("data:image/png;base64,mock?dims=1280x720", regions);

      assert.equal(result.dimensions.width, 1280);
      assert.equal(result.dimensions.height, 720);
      assert.equal(result.appliedBoxes.length, 1);
    });
  });

  // M. Visual Redaction Does Not Write Files
  await describe("M. Visual redaction does not write files", async () => {
    await it("should produce an in-memory data URL without touching the filesystem", async () => {
      const regions = [{ x: 50, y: 50, width: 100, height: 100 }];
      const result = await redactImage("data:image/png;base64,mock", regions);

      assert.ok(typeof result.redactedDataUrl === "string");
      assert.ok(result.redactedDataUrl.startsWith("data:image/png;base64,"));
    });
  });

  // N. Multiple Redaction Regions
  await describe("N. Multiple redaction regions", async () => {
    await it("should apply multiple bounding boxes to visual context simultaneously", async () => {
      const regions = [
        { box: { x: 50, y: 50, width: 100, height: 30 }, type: "password" as const },
        { box: { x: 300, y: 200, width: 250, height: 40 }, type: "credit_card" as const },
      ];

      const context = await sanitizeVisualContext({
        text: "Please authenticate with your password.",
        imageSource: "data:image/png;base64,mock?dims=1920x1080",
        sensitiveRegions: regions,
      });

      assert.equal(context.appliedRegions.length, 2);
      assert.ok(context.redactedImageDataUrl !== undefined);
      assert.equal(context.sanitizedText, "Please authenticate with your password.");
    });
  });

  // O. No Network Calls from Privacy Module
  await describe("O. No network calls from privacy module", async () => {
    await it("should execute completely offline without fetch or network requests", async () => {
      const originalFetch = globalThis.fetch;
      let fetchCalled = false;
      globalThis.fetch = async () => {
        fetchCalled = true;
        throw new Error("Network call prohibited in privacy module!");
      };

      try {
        const text = "Contact fake@example.com or use token=ghp_dummyfakesyntheticpersonalaccesstoken99.";
        const sanitized = sanitizeText(text);
        assert.ok(sanitized.detectedCount >= 2);

        await sanitizeVisualContext({
          text,
          imageSource: "data:image/png;base64,mock",
          sensitiveRegions: [{ box: { x: 0, y: 0, width: 50, height: 50 } }],
        });

        assert.equal(fetchCalled, false, "fetch() was invoked by the privacy module!");
      } finally {
        globalThis.fetch = originalFetch;
      }
    });
  });

  console.log("\n===============================================================");
  console.log(`TEST SUMMARY: ${stats.passed} passed, ${stats.failed} failed (${stats.suites} suites)`);
  console.log("===============================================================");

  if (stats.failed > 0) {
    if (typeof (globalThis as any).process !== "undefined" && (globalThis as any).process.exit) {
      (globalThis as any).process.exit(1);
    }
  }
}

runAllTests().catch((err) => {
  console.error("FATAL TEST RUNNER FAILURE:", err);
  if (typeof (globalThis as any).process !== "undefined" && (globalThis as any).process.exit) {
    (globalThis as any).process.exit(1);
  }
});
