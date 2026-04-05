import type { BridgeConfig } from "./config.js";

/**
 * CLI flags and options for the Cursor agent, excluding the final prompt argument.
 */
export function buildAgentFixedArgs(
  config: BridgeConfig,
  workspaceDir: string,
  model: string,
  stream: boolean,
  opts?: { resumeChatId?: string },
): string[] {
  const args = ["--print"];
  if (config.approveMcps) args.push("--approve-mcps");
  if (config.force) args.push("--force");
  if (config.chatOnlyWorkspace) args.push("--trust");
  args.push("--mode", "ask");
  args.push("--workspace", workspaceDir);
  args.push("--model", model);
  if (opts?.resumeChatId) {
    args.push("--resume", opts.resumeChatId);
  }
  if (stream) {
    args.push("--stream-partial-output", "--output-format", "stream-json");
  } else {
    args.push("--output-format", "text");
  }
  return args;
}

/**
 * Build CLI arguments for running the Cursor agent.
 */
export function buildAgentCmdArgs(
  config: BridgeConfig,
  workspaceDir: string,
  model: string,
  prompt: string,
  stream: boolean,
  opts?: { resumeChatId?: string },
): string[] {
  return [...buildAgentFixedArgs(config, workspaceDir, model, stream, opts), prompt];
}
