import type { IncomingMessage } from "node:http";
import { describe, expect, it } from "vitest";

import { buildPromptFromMessages } from "./openai.js";
import {
  computeReuseAgentPrompt,
  extractRawSessionKey,
  extractRawSessionKeyWithSource,
  pickStickyConfigDir,
  stripLegacyIncompleteAssistantSlotDelta,
  stripRedundantLeadingAssistantFromReuseDelta,
  storeKeyForSession,
} from "./session-reuse.js";

function mockReq(headers: Record<string, string | string[] | undefined>): IncomingMessage {
  return { headers } as IncomingMessage;
}

describe("computeReuseAgentPrompt", () => {
  it("requires new chat when no entry", () => {
    expect(
      computeReuseAgentPrompt({ fullPrompt: "hello", entry: undefined }),
    ).toEqual({ agentPrompt: "hello", needsNewChat: true });
  });

  it("uses delta when new prompt extends stored prefix", () => {
    const entry = {
      chatId: "550e8400-e29b-41d4-a716-446655440000",
      lastFlattenedPrompt: "User: hi\n\nAssistant: hey\n\nUser: ",
    };
    expect(
      computeReuseAgentPrompt({
        fullPrompt: `${entry.lastFlattenedPrompt}next`,
        entry,
      }),
    ).toEqual({ agentPrompt: "next", needsNewChat: false });
  });

  it("treats identical prompt as full resend", () => {
    const entry = {
      chatId: "550e8400-e29b-41d4-a716-446655440000",
      lastFlattenedPrompt: "same",
    };
    expect(
      computeReuseAgentPrompt({ fullPrompt: "same", entry }),
    ).toEqual({ agentPrompt: "same", needsNewChat: false });
  });

  it("detects compaction when prefix does not match", () => {
    const entry = {
      chatId: "550e8400-e29b-41d4-a716-446655440000",
      lastFlattenedPrompt: "old transcript",
    };
    expect(
      computeReuseAgentPrompt({
        fullPrompt: "rewritten transcript",
        entry,
      }),
    ).toEqual({ agentPrompt: "rewritten transcript", needsNewChat: true });
  });

  it("strips a leading Assistant block from the delta (legacy sessions.json prefix)", () => {
    const last =
      "System:\nS\n\nUser: u1\n\nAssistant:";
    const full =
      "System:\nS\n\nUser: u1\n\nAssistant: long reply\n\nUser: u2\n\nAssistant:";
    const { agentPrompt, needsNewChat } = computeReuseAgentPrompt({
      fullPrompt: full,
      entry: { chatId: "c1", lastFlattenedPrompt: last },
    });
    expect(needsNewChat).toBe(false);
    expect(agentPrompt).toBe("User: u2\n\nAssistant:");
  });

  it("stripLegacyIncompleteAssistantSlotDelta drops text after a bare Assistant: slot", () => {
    expect(
      stripLegacyIncompleteAssistantSlotDelta(" long reply\n\nUser: u2\n\nAssistant:"),
    ).toBe("User: u2\n\nAssistant:");
  });

  it("stripRedundantLeadingAssistantFromReuseDelta handles multiple stale Assistant blocks", () => {
    const delta =
      "\n\nAssistant: first\n\nAssistant: second\n\nUser: fresh\n\nAssistant:";
    expect(stripRedundantLeadingAssistantFromReuseDelta(delta)).toBe(
      "User: fresh\n\nAssistant:",
    );
  });

  it("persisted request-time prefix plus legacy strip yields only the new user turn", () => {
    const turn1Request = buildPromptFromMessages([
      { role: "user", content: "first" },
    ]);
    const { agentPrompt: p1 } = computeReuseAgentPrompt({
      fullPrompt: turn1Request,
      entry: undefined,
    });
    expect(p1).toBe(turn1Request);

    const turn2Request = buildPromptFromMessages([
      { role: "user", content: "first" },
      { role: "assistant", content: "Hello back" },
      { role: "user", content: "second" },
    ]);
    const { agentPrompt: p2 } = computeReuseAgentPrompt({
      fullPrompt: turn2Request,
      entry: { chatId: "c1", lastFlattenedPrompt: turn1Request },
    });
    expect(p2).toBe("User: second\n\nAssistant:");
  });
});

describe("pickStickyConfigDir", () => {
  it("returns undefined for empty dirs", () => {
    expect(pickStickyConfigDir("/ws", "key", [])).toBeUndefined();
  });

  it("returns the only dir", () => {
    expect(pickStickyConfigDir("/ws", "key", ["/a"])).toBe("/a");
  });

  it("is stable for the same workspace and key", () => {
    const dirs = ["/acc0", "/acc1", "/acc2"];
    const a = pickStickyConfigDir("/ws", "thread-1", dirs);
    const b = pickStickyConfigDir("/ws", "thread-1", dirs);
    expect(a).toBe(b);
    expect(dirs).toContain(a);
  });

  it("usually differs for different keys", () => {
    const dirs = ["/acc0", "/acc1", "/acc2", "/acc3", "/acc4"];
    const a = pickStickyConfigDir("/ws", "thread-a", dirs);
    const b = pickStickyConfigDir("/ws", "thread-b", dirs);
    expect(a).toBeDefined();
    expect(b).toBeDefined();
  });
});

describe("storeKeyForSession", () => {
  it("namespaces by workspace and config dir", () => {
    const k1 = storeKeyForSession("/ws", "/cfg", "user1");
    const k2 = storeKeyForSession("/ws2", "/cfg", "user1");
    const k3 = storeKeyForSession("/ws", "/cfg2", "user1");
    expect(k1).not.toBe(k2);
    expect(k1).not.toBe(k3);
  });
});

describe("extractRawSessionKeyWithSource", () => {
  it("prefers x-openclaw-session-key over body.user", () => {
    const req = mockReq({ "x-openclaw-session-key": "sk-from-header" });
    const body = { user: "sk-from-body" };
    expect(extractRawSessionKeyWithSource(req, body)).toEqual({
      rawKey: "sk-from-header",
      source: "x-openclaw-session-key",
    });
    expect(extractRawSessionKey(req, body)).toBe("sk-from-header");
  });

  it("falls back to body.user", () => {
    const req = mockReq({});
    expect(
      extractRawSessionKeyWithSource(req, { user: "  u1  " })?.rawKey,
    ).toBe("u1");
    expect(extractRawSessionKeyWithSource(req, { user: "  u1  " })?.source).toBe(
      "body.user",
    );
  });

  it("reads metadata.user_id for Anthropic-shaped bodies", () => {
    const req = mockReq({});
    expect(
      extractRawSessionKeyWithSource(req, {
        metadata: { user_id: "anth-user" },
      }),
    ).toEqual({ rawKey: "anth-user", source: "metadata.user_id" });
  });
});
