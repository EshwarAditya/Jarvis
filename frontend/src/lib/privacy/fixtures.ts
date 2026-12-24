/**
 * SYNTHETIC TEST FIXTURES FOR TITAN PRIVACY FIREWALL.
 *
 * ALL VALUES IN THIS FILE ARE EXCLUSIVELY SYNTHETIC, DUMMY, AND FAKE DATA.
 * NONE OF THESE REPRESENTS REAL PASSWORDS, CREDENTIALS, CARDS, OR IDENTIFIERS.
 */

export const SYNTHETIC_TEST_FIXTURES = {
  PASSWORDS: [
    "password SuperSecret123",
    "password: P@ssw0rdFake999!",
    "passwd=MockSecretPhrase456",
    "pwd: TestDummyPassword_789",
  ],
  TOKENS_AND_KEYS: [
    "Bearer fake-token-for-testing-only-1234567890",
    "api_key: sk-mockfakeapikeyforvalidationpurposesonly000",
    "token=ghp_dummyfakesyntheticpersonalaccesstoken99",
    "secret: fake_api_secret_key_string_0000000000",
  ],
  CARDS: [
    "4111 1111 1111 1111", // Standard fake Visa test number
    "5555-5555-5555-4444", // Standard fake MasterCard test number
    "378282246310005", // Standard fake Amex 15-digit test number
  ],
  EMAILS: [
    "fake@example.com",
    "mock.developer@synthetic-test-domain.org",
    "privacy_test_user_42@example.net",
  ],
  PHONES: [
    "+1-555-0199",
    "+1 (555) 018-9999",
    "(555) 234-5678",
    "555-867-5309",
  ],
  NON_SENSITIVE_TEXTS: [
    "Welcome to TITAN AI assistant.",
    "The application version is v1.0.0 and runs on port 8000.",
    "There are 42 items in the shopping cart and 1234 active users.",
    "Remember to set your password policy according to organizational guidelines.",
    "Send an email or message whenever you need assistance.",
    "The current server IP is 127.0.0.1 with subnet 192.168.1.1.",
    "Please do not share your secret or token with anyone.",
  ],
} as const;
