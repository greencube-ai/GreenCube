import assert from "node:assert/strict";
import test from "node:test";
import { entitlementFromResponse, shouldCacheEntitlement } from "../src/lib/entitlement";

// The lockout found by audit on 2026-09-22: any failure to reach Supabase was
// read as "not paid", cached, and shown to paying customers as "this account
// doesn't have an active license yet".

test("a failed lookup is unknown, never 'not paid'", () => {
  // Shapes supabase-js actually returns: a network failure, and a paused or
  // unhealthy project answering with an HTTP error.
  assert.equal(entitlementFromResponse(null, { message: "TypeError: Failed to fetch" }), "unknown");
  assert.equal(entitlementFromResponse(null, { message: "Service Unavailable", code: "503" }), "unknown");
  // An error wins even if some data came with it.
  assert.equal(entitlementFromResponse({ status: "active" }, { message: "partial" }), "unknown");
});

test("a real answer is still a real answer", () => {
  assert.equal(entitlementFromResponse({ status: "active" }, null), "active");
  // No row: RLS found nothing for this email — they have not paid with it.
  assert.equal(entitlementFromResponse(null, null), "none");
  assert.equal(entitlementFromResponse(undefined, null), "none");
  // Refunded is a real "no".
  assert.equal(entitlementFromResponse({ status: "refunded" }, null), "none");
});

test("only a real answer may reach the offline cache", () => {
  // Writing "unknown" as "not paid" is exactly how the lockout happened: it
  // overwrote a saved licence and locked the person out on the next launch.
  assert.equal(shouldCacheEntitlement("unknown"), false);
  assert.equal(shouldCacheEntitlement("active"), true);
  assert.equal(shouldCacheEntitlement("none"), true);
});
