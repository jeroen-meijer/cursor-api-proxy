import * as crypto from "node:crypto";
import * as fs from "node:fs";
import type * as http from "node:http";
import * as path from "node:path";

import type { BridgeConfig } from "./config.js";
import { getNextAccountConfigDir } from "./account-pool.js";
import { run } from "./process.js";

export type SessionEntry = {
  chatId: string;
  lastFlattenedPrompt: string;
};

type PersistedSessionsFile = {
  version: 1;
  entries: Record<string, SessionEntry>;
};

function hashKey(parts: string[]): string {
  const h = crypto.createHash("sha256");
  for (const p of parts) {
    h.update(p);
    h.update("\0");
  }
  return h.digest("hex");
}

/** Deterministic account dir for a client session key (stable Cursor chat + credentials). */
export function pickStickyConfigDir(
  workspaceDir: string,
  rawClientKey: string,
  configDirs: string[],
): string | undefined {
  if (configDirs.length === 0) return undefined;
  if (configDirs.length === 1) return configDirs[0];
  const digest = crypto
    .createHash("sha256")
    .update(workspaceDir)
    .update("\0")
    .update(rawClientKey)
    .digest();
  const idx = digest.readUInt32BE(0) % configDirs.length;
  return configDirs[idx];
}

const FLATTENED_COMPLETION_SLOT = "\n\nAssistant:";

/**
 * Legacy `sessions.json` entries end with a bare `\\n\\nAssistant:` slot (no reply text).
 * The next flattened prompt continues with ` <reply>\\n\\nUser:` — that leading tail is
 * already in the resumed Cursor chat; drop everything before the next `User:` block.
 */
export function stripLegacyIncompleteAssistantSlotDelta(delta: string): string {
  const idx = delta.indexOf("\n\nUser:");
  if (idx === -1) return delta;
  return delta.slice(idx + 2);
}

/**
 * When the delta itself begins with `Assistant: …` (some edge shapes), the resumed chat
 * already holds that turn. Strip until the next `User:` block (bounded loop).
 */
export function stripRedundantLeadingAssistantFromReuseDelta(delta: string): string {
  let d = delta;
  for (let guard = 0; guard < 16; guard += 1) {
    const head = d.trimStart();
    if (!head.startsWith("Assistant:")) break;
    const idx = d.indexOf("\n\nUser:");
    if (idx === -1) break;
    d = d.slice(idx + 2);
  }
  return d;
}

export function computeReuseAgentPrompt(params: {
  fullPrompt: string;
  entry?: SessionEntry | undefined;
}): { agentPrompt: string; needsNewChat: boolean } {
  const { fullPrompt, entry } = params;
  if (!entry?.chatId) {
    return { agentPrompt: fullPrompt, needsNewChat: true };
  }
  const last = entry.lastFlattenedPrompt ?? "";
  if (last.length > 0 && fullPrompt.startsWith(last)) {
    let delta = fullPrompt.slice(last.length);
    if (delta.trim() === "") {
      return { agentPrompt: fullPrompt, needsNewChat: false };
    }
    if (last.endsWith(FLATTENED_COMPLETION_SLOT)) {
      delta = stripLegacyIncompleteAssistantSlotDelta(delta);
    }
    delta = stripRedundantLeadingAssistantFromReuseDelta(delta);
    const agentPrompt = delta.trim() === "" ? fullPrompt : delta;
    return { agentPrompt, needsNewChat: false };
  }
  return { agentPrompt: fullPrompt, needsNewChat: true };
}

export function storeKeyForSession(
  workspaceDir: string,
  configDir: string | undefined,
  rawClientKey: string,
): string {
  return hashKey([workspaceDir, configDir ?? "", rawClientKey]);
}

function parseUuidFromCreateChatStdout(stdout: string): string | undefined {
  const lines = stdout
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const uuidRe =
    /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]!;
    if (uuidRe.test(line)) return line;
  }
  return undefined;
}

export async function runAgentCreateChat(params: {
  agentBin: string;
  workspaceDir: string;
  configDir: string | undefined;
  timeoutMs: number;
  maxMode: boolean;
  signal?: AbortSignal;
}): Promise<{ ok: true; chatId: string } | { ok: false; error: string }> {
  const out = await run(params.agentBin, ["create-chat"], {
    cwd: params.workspaceDir,
    timeoutMs: params.timeoutMs,
    maxMode: params.maxMode,
    configDir: params.configDir,
    signal: params.signal,
  });
  if (out.code !== 0) {
    return {
      ok: false,
      error: out.stderr.trim() || `create-chat exited with code ${out.code}`,
    };
  }
  const chatId = parseUuidFromCreateChatStdout(out.stdout);
  if (!chatId) {
    return {
      ok: false,
      error: `create-chat produced no chat UUID (stdout: ${out.stdout.slice(0, 200)})`,
    };
  }
  return { ok: true, chatId };
}

function createKeyQueue() {
  const tails = new Map<string, Promise<unknown>>();
  return function runExclusive<T>(key: string, fn: () => Promise<T>): Promise<T> {
    const prev = tails.get(key) ?? Promise.resolve();
    const done = prev.then(() => fn());
    tails.set(key, done.then(() => undefined, () => undefined));
    return done;
  };
}

const runExclusive = createKeyQueue();

export class SessionReuseStore {
  private readonly map = new Map<string, SessionEntry>();
  private readonly persistPath?: string;

  constructor(persistPath?: string) {
    this.persistPath = persistPath;
    if (persistPath && fs.existsSync(persistPath)) {
      try {
        const raw = fs.readFileSync(persistPath, "utf-8");
        const parsed = JSON.parse(raw) as PersistedSessionsFile;
        if (parsed?.version === 1 && parsed.entries && typeof parsed.entries === "object") {
          for (const [k, v] of Object.entries(parsed.entries)) {
            if (
              v &&
              typeof v.chatId === "string" &&
              typeof v.lastFlattenedPrompt === "string"
            ) {
              this.map.set(k, v);
            }
          }
        }
      } catch {
        /* ignore corrupt store */
      }
    }
  }

  get(key: string): SessionEntry | undefined {
    return this.map.get(key);
  }

  set(key: string, entry: SessionEntry): void {
    this.map.set(key, entry);
    this.flush();
  }

  private flush(): void {
    if (!this.persistPath) return;
    try {
      const dir = path.dirname(this.persistPath);
      fs.mkdirSync(dir, { recursive: true });
      const payload: PersistedSessionsFile = {
        version: 1,
        entries: Object.fromEntries(this.map),
      };
      fs.writeFileSync(this.persistPath, JSON.stringify(payload), "utf-8");
    } catch {
      /* ignore persist errors */
    }
  }
}

let globalSessionStore: SessionReuseStore | null = null;

export function initSessionReuseStore(persistPath?: string): void {
  globalSessionStore = new SessionReuseStore(persistPath);
}

export function getSessionReuseStore(): SessionReuseStore | null {
  return globalSessionStore;
}

export type OpenAiLikeBody = { user?: string };
export type AnthropicLikeBody = {
  metadata?: { user_id?: string };
};

export type RawSessionKeySource =
  | "x-openclaw-session-key"
  | "x-cursor-agent-session"
  | "body.user"
  | "metadata.user_id";

export function extractRawSessionKeyWithSource(
  req: http.IncomingMessage,
  body: OpenAiLikeBody | AnthropicLikeBody,
): { rawKey: string; source: RawSessionKeySource } | undefined {
  const h = req.headers;
  const openclawHeader = firstHeader(h, "x-openclaw-session-key");
  if (openclawHeader) {
    return { rawKey: openclawHeader, source: "x-openclaw-session-key" };
  }
  const cursorHeader = firstHeader(h, "x-cursor-agent-session");
  if (cursorHeader) {
    return { rawKey: cursorHeader, source: "x-cursor-agent-session" };
  }
  if ("user" in body && typeof body.user === "string" && body.user.trim()) {
    return { rawKey: body.user.trim(), source: "body.user" };
  }
  if (
    "metadata" in body &&
    body.metadata &&
    typeof body.metadata.user_id === "string" &&
    body.metadata.user_id.trim()
  ) {
    return { rawKey: body.metadata.user_id.trim(), source: "metadata.user_id" };
  }
  return undefined;
}

export function extractRawSessionKey(
  req: http.IncomingMessage,
  body: OpenAiLikeBody | AnthropicLikeBody,
): string | undefined {
  return extractRawSessionKeyWithSource(req, body)?.rawKey;
}

function firstHeader(
  headers: http.IncomingHttpHeaders,
  name: string,
): string | undefined {
  const v = headers[name];
  if (Array.isArray(v)) {
    const s = v[0]?.trim();
    return s || undefined;
  }
  if (typeof v === "string") {
    const s = v.trim();
    return s || undefined;
  }
  return undefined;
}

export type PreparedSessionReuse = {
  agentPrompt: string;
  configDir: string | undefined;
  resumeChatId?: string;
  /**
   * Persist mapping after a successful agent run (exit code 0).
   * Handlers pass assistant text for API symmetry; storage uses the request flatten only
   * so the prefix always matches the next OpenClaw `messages` serialization (stream text can
   * diverge slightly and would break `startsWith`, minting a new Cursor chat every turn).
   */
  onAgentSuccess: (assistantContent: string) => void;
};

/**
 * When session reuse is disabled, missing client key, or ACP mode: full prompt, round-robin account.
 */
function logSessionReuseVerbose(message: string, config: BridgeConfig): void {
  if (!config.verbose) return;
  console.log(`[${new Date().toISOString()}] [session-reuse] ${message}`);
}

/** When verbose + a resume chat was selected, explain why sessions.json was not updated. */
export function logSessionReuseMappingNotPersisted(
  verbose: boolean,
  reuseResumeId: string | undefined,
  reason: string,
): void {
  if (!verbose || !reuseResumeId) return;
  console.log(
    `[${new Date().toISOString()}] [session-reuse] mapping not persisted: ${reason}`,
  );
}

/** Structured line per request when `CURSOR_BRIDGE_SESSION_REUSE_TRACE=1` (JSON after the prefix). */
export function logSessionReuseTraceJson(
  config: BridgeConfig,
  payload: Record<string, string | number | boolean | null | undefined>,
): void {
  if (!config.sessionReuseTrace) return;
  const cleaned = Object.fromEntries(
    Object.entries(payload).filter(
      ([, v]) => v !== undefined && v !== null && v !== "",
    ),
  );
  console.log(
    `[${new Date().toISOString()}] [session-reuse-trace] ${JSON.stringify(cleaned)}`,
  );
}

export async function prepareSessionReuse(params: {
  config: BridgeConfig;
  req: http.IncomingMessage;
  body: OpenAiLikeBody | AnthropicLikeBody;
  fullFlattenedPrompt: string;
  workspaceDir: string;
  signal?: AbortSignal;
}): Promise<PreparedSessionReuse> {
  const { config, req, body, fullFlattenedPrompt, workspaceDir, signal } = params;
  const noopSuccess: (assistantContent: string) => void = () => {};

  if (!config.sessionReuse || config.useAcp) {
    logSessionReuseVerbose(
      `skipped: sessionReuse=${config.sessionReuse} useAcp=${config.useAcp}`,
      config,
    );
    logSessionReuseTraceJson(config, {
      stage: "prepare",
      outcome: "skipped",
      reason: "reuse_off_or_acp",
      sessionReuse: config.sessionReuse,
      useAcp: config.useAcp,
      workspace: path.basename(workspaceDir),
      flattenedChars: fullFlattenedPrompt.length,
    });
    return {
      agentPrompt: fullFlattenedPrompt,
      configDir: getNextAccountConfigDir(),
      onAgentSuccess: noopSuccess,
    };
  }

  const extracted = extractRawSessionKeyWithSource(req, body);
  if (!extracted) {
    logSessionReuseVerbose(
      "skipped: no client session key (no x-openclaw-session-key / x-cursor-agent-session header, empty body.user, empty metadata.user_id)",
      config,
    );
    logSessionReuseTraceJson(config, {
      stage: "prepare",
      outcome: "skipped",
      reason: "no_client_key",
      workspace: path.basename(workspaceDir),
      flattenedChars: fullFlattenedPrompt.length,
    });
    return {
      agentPrompt: fullFlattenedPrompt,
      configDir: getNextAccountConfigDir(),
      onAgentSuccess: noopSuccess,
    };
  }
  const { rawKey, source } = extracted;

  const store = getSessionReuseStore();
  if (!store) {
    logSessionReuseVerbose(
      "skipped: session store not initialized (session reuse enabled but initSessionReuseStore did not run?)",
      config,
    );
    logSessionReuseTraceJson(config, {
      stage: "prepare",
      outcome: "skipped",
      reason: "no_session_store",
      clientKey: rawKey,
      keySource: source,
      workspace: path.basename(workspaceDir),
      flattenedChars: fullFlattenedPrompt.length,
    });
    return {
      agentPrompt: fullFlattenedPrompt,
      configDir: getNextAccountConfigDir(),
      onAgentSuccess: noopSuccess,
    };
  }

  const dirs = config.configDirs ?? [];
  const configDir =
    pickStickyConfigDir(workspaceDir, rawKey, dirs) ?? getNextAccountConfigDir();

  const sk = storeKeyForSession(workspaceDir, configDir, rawKey);

  return runExclusive(sk, async () => {
    const entry = store.get(sk);
    const { agentPrompt, needsNewChat } = computeReuseAgentPrompt({
      fullPrompt: fullFlattenedPrompt,
      entry,
    });

    let resumeChatId = entry?.chatId;
    let mintedNewCursorChat = false;
    if (needsNewChat || !resumeChatId) {
      logSessionReuseVerbose(
        `create-chat: source=${source} rawKey=${rawKey} storeKey=${sk.slice(0, 12)}… ` +
          `reason=${!resumeChatId ? "no_stored_chat" : "needs_new_chat"} ` +
          `flattenedPromptChars=${fullFlattenedPrompt.length}`,
        config,
      );
      const created = await runAgentCreateChat({
        agentBin: config.agentBin,
        workspaceDir,
        configDir,
        timeoutMs: Math.min(config.timeoutMs, 120_000),
        maxMode: config.maxMode,
        signal,
      });
      if (!created.ok) {
        throw new Error(created.error);
      }
      resumeChatId = created.chatId;
      mintedNewCursorChat = true;
    } else {
      logSessionReuseVerbose(
        `resume: source=${source} rawKey=${rawKey} storeKey=${sk.slice(0, 12)}… ` +
          `chatId=${resumeChatId} needsNewChat=false ` +
          `agentPromptChars=${agentPrompt.length} (flattened=${fullFlattenedPrompt.length})`,
        config,
      );
    }

    const chatIdFinal = resumeChatId;
    if (!chatIdFinal) {
      throw new Error("session reuse: missing cursor chat id after prepare");
    }
    const promptMode = mintedNewCursorChat
      ? "new_cursor_chat"
      : agentPrompt.length < fullFlattenedPrompt.length
        ? "delta"
        : "full";

    logSessionReuseTraceJson(config, {
      stage: "prepare",
      outcome: "ok",
      workspace: path.basename(workspaceDir),
      clientKey: rawKey,
      keySource: source,
      storeKeyPrefix: sk.slice(0, 16),
      cursorChatId: chatIdFinal,
      mintedNewCursorChat,
      needsNewChat,
      promptMode,
      agentPromptChars: agentPrompt.length,
      flattenedChars: fullFlattenedPrompt.length,
      configDir: configDir ? path.basename(configDir) : "",
    });

    return {
      agentPrompt,
      configDir,
      resumeChatId: chatIdFinal,
      onAgentSuccess: (_assistantContent: string) => {
        const lastFlattenedPrompt = fullFlattenedPrompt;
        store.set(sk, {
          chatId: chatIdFinal,
          lastFlattenedPrompt,
        });
        logSessionReuseVerbose(
          `persisted: chatId=${chatIdFinal} storeKey=${sk.slice(0, 12)}… ` +
            `lastFlattenedPromptChars=${lastFlattenedPrompt.length}`,
          config,
        );
        logSessionReuseTraceJson(config, {
          stage: "persist",
          outcome: "ok",
          clientKey: rawKey,
          keySource: source,
          storeKeyPrefix: sk.slice(0, 16),
          cursorChatId: chatIdFinal,
          flattenedChars: lastFlattenedPrompt.length,
        });
      },
    };
  });
}
