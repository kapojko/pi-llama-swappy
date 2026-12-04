/**
 * llama-swappy model catalog: the `GET /llama-swappy/info` payload, its
 * human-readable formatting for `/llama-swappy list` and `info`, and the
 * mapping of catalog entries to Pi model definitions.
 */
import type { Model, ModelThinkingLevel, ThinkingLevelMap } from "@earendil-works/pi-ai";
import { INFO_PATH, controlUrl, requestSignal } from "./config.ts";

const DEFAULT_CONTEXT_WINDOW = 8192;

/** One model entry of the /llama-swappy/info "models" array. */
export interface SwappyInfoModel {
  key: string;
  name?: string;
  /**
   * Per-model switch (llama-swappy ≥ 1.15). `enabled: false` keeps the
   * model configured but never loadable: requests for it get 403 and it
   * is hidden from GET /v1/models. Absent on older servers, where every
   * model is enabled.
   */
  enabled?: boolean;
  contextSize?: number;
  slots?: number;
  maxTokens?: number;
  reasoning?: boolean;
  input?: string[];
  /**
   * The effort level the server uses when a client sends none
   * (llama-swappy ≥ 1.16), e.g. "high".
   */
  defaultReasoningEffort?: string;
  /**
   * The chat template's reasoning-effort capabilities (llama-swappy
   * ≥ 1.16, probed from the engine's /props): the effort values the
   * template renders distinctly — "none" disables thinking — and the
   * ones llama-server rejects with a 400. Older servers and engines
   * without the endpoint (e.g. Strata) report neither.
   */
  reasoningEffortLevels?: string[];
  reasoningEffortRejected?: string[];
}

export interface SwappyCurrentModel {
  key: string;
  name?: string;
  secondsToUnload?: number;
}

/**
 * Idle poweroff state (llama-swappy ≥ 1.10); the server always sends
 * the object ("disabled" when off), so absence means an older server.
 */
export interface SwappyPoweroff {
  enabled: boolean;
  idleSeconds?: number;
  status?: string; // "disabled" | "waiting" | "counting" | "initiated" | "failed"
  secondsLeft?: number;
  note?: string;
  error?: string;
}

export interface SwappyInfo {
  version?: string;
  current?: SwappyCurrentModel | null;
  poweroff?: SwappyPoweroff;
  models?: SwappyInfoModel[];
}

/** An omitted `enabled` key (older servers) counts as enabled. */
export function isModelEnabled(m: SwappyInfoModel): boolean {
  return m.enabled !== false;
}

/** Fetch the llama-swappy self-description. */
export async function fetchSwappyInfo(
  endpoint: string,
  apiKey: string | undefined,
  signal: AbortSignal,
): Promise<SwappyInfo> {
  const url = controlUrl(endpoint, INFO_PATH);
  const response = await fetch(url, {
    signal: requestSignal(signal),
    headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : undefined,
  });
  if (!response.ok) {
    throw new Error(`GET ${url} failed: ${response.status} ${response.statusText}`);
  }
  const data = (await response.json()) as SwappyInfo;
  if (!Array.isArray(data.models)) {
    throw new Error(`Unexpected /llama-swappy/info response: no "models" array`);
  }
  return data;
}

export function formatUptime(seconds: number): string {
  const m = Math.max(0, Math.round(seconds / 60));
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : `${m}m`;
}

/** One line about the idle poweroff state; empty for older servers. */
export function formatPoweroff(p: SwappyPoweroff | undefined): string {
  if (!p) return "";
  if (!p.enabled) return "poweroff: disabled";
  switch (p.status) {
    case "counting":
      return `poweroff: on — powers off in ~${formatUptime(p.secondsLeft ?? 0)} (after ${p.idleSeconds ?? "?"}s idle)`;
    case "waiting":
      return "poweroff: on — waiting (counting starts after first model load+unload)";
    case "initiated":
      return "poweroff: on — poweroff command executed, system should be shutting down";
    case "failed":
      return `poweroff: FAILED — counting stopped${p.error ? `: ${p.error}` : ""}`;
    default:
      return `poweroff: on — status ${p.status ?? "unknown"}${p.note ? ` (${p.note})` : ""}`;
  }
}

/** Format the model catalog for /llama-swappy list. */
export function formatModelList(info: SwappyInfo, label?: string): string {
  const models = info.models ?? [];
  const lines = models.map((m) => {
    const enabled = isModelEnabled(m);
    const marker = !enabled ? "✕" : info.current?.key === m.key ? "●" : " ";
    const bits: string[] = [];
    if (!enabled) bits.push("disabled");
    if (m.contextSize) bits.push(`ctx ${m.contextSize}`);
    if (m.slots) bits.push(`slots ${m.slots}`);
    if (m.maxTokens) bits.push(`max ${m.maxTokens}`);
    if (m.reasoning) bits.push("reasoning");
    if (m.input?.includes("image")) bits.push("vision");
    const levels = m.reasoningEffortLevels;
    if (levels?.length) {
      // Mark the model's default effort level with an asterisk.
      const def = m.defaultReasoningEffort?.trim().toLowerCase();
      bits.push(
        `efforts ${levels.map((l) => (def && l.trim().toLowerCase() === def ? `${l}*` : l)).join(",")}`,
      );
    } else if (m.defaultReasoningEffort) {
      bits.push(`effort default ${m.defaultReasoningEffort}`);
    }
    const name = m.name && m.name !== m.key ? ` — ${m.name}` : "";
    const meta = bits.length ? ` (${bits.join(", ")})` : "";
    return `${marker} ${m.key}${name}${meta}`;
  });
  const header = label ? `${label} models:` : "llama-swappy models:";
  return [header, ...lines].join("\n");
}

// --------------------------------------------------------------------------
// Reasoning-effort capability handling
// --------------------------------------------------------------------------

/** Pi's thinking levels in ascending order. */
const LEVEL_ORDER = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;

type Level = (typeof LEVEL_ORDER)[number];

const LEVELS: ReadonlySet<string> = new Set(LEVEL_ORDER);

/** Pi levels a server may accept ("off" is the provider's "none"). */
const PI_LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;

function isLevel(v: string): v is Level {
  return LEVELS.has(v);
}

/**
 * The effort levels a model accepts, as a Pi-level set ("none" becomes
 * "off"), or undefined when the server reported no caps. Prefers the
 * explicit rejection list (every non-rejected candidate is accepted);
 * falls back to the reported levels.
 */
export function supportedEffortLevels(m: SwappyInfoModel): ReadonlySet<string> | undefined {
  let raw: Set<string> | undefined;
  if (m.reasoningEffortRejected) {
    const rejected = new Set(m.reasoningEffortRejected);
    raw = new Set([...PI_LEVELS, "none"].filter((l) => !rejected.has(l)));
  } else if (m.reasoningEffortLevels) {
    raw = new Set(m.reasoningEffortLevels);
  }
  if (!raw) return undefined;
  // The provider spells thinking-off "none"; Pi calls it "off".
  if (raw.delete("none")) raw.add("off");
  return raw;
}

/**
 * Map each Pi thinking level to the effort string the server expects,
 * or null to hide the level (Pi offers nothing for it on this model).
 * Every level is mapped explicitly: levels left out of a map fall back
 * to provider defaults instead of being hidden.
 */
export function buildThinkingLevelMap(m: SwappyInfoModel): ThinkingLevelMap | undefined {
  const supported = supportedEffortLevels(m);
  if (!supported) return undefined;
  const map: ThinkingLevelMap = {};
  for (const level of PI_LEVELS) {
    map[level] = supported.has(level) ? level : null;
  }
  map.off = supported.has("off") ? "none" : null;
  return map;
}

/**
 * Nearest supported level at or above the requested one (Pi clamps the
 * same way on model switch); falls back to the lowest supported level.
 */
function clampLevel(level: string, supported: ReadonlySet<string>): Level {
  if (supported.has(level)) return level as Level;
  const idx = LEVEL_ORDER.indexOf(level as Level);
  if (idx >= 0) {
    for (let i = idx + 1; i < LEVEL_ORDER.length; i++) {
      if (supported.has(LEVEL_ORDER[i])) return LEVEL_ORDER[i];
    }
    for (let i = idx - 1; i >= 0; i--) {
      if (supported.has(LEVEL_ORDER[i])) return LEVEL_ORDER[i];
    }
  }
  for (const l of LEVEL_ORDER) {
    if (supported.has(l)) return l;
  }
  return "off";
}

/**
 * The thinking level to apply after a model switch, or undefined to
 * leave the current one alone. With `applyDefault` (an explicit switch)
 * the model's default effort takes precedence — clamped to the
 * supported set — otherwise the current level is only clamped when the
 * model does not support it. Session restores pass applyDefault: false
 * to keep the level recorded in the session.
 */
export function pickThinkingLevel(
  m: SwappyInfoModel,
  current: ModelThinkingLevel,
  applyDefault: boolean,
): ModelThinkingLevel | undefined {
  if (m.reasoning === false) return undefined;
  const supported = supportedEffortLevels(m);
  if (applyDefault) {
    const def = m.defaultReasoningEffort?.trim().toLowerCase();
    const level: string = def === "none" || def === "off" ? "off" : (def ?? "");
    if (level && isLevel(level)) {
      return supported ? clampLevel(level, supported) : level;
    }
  }
  if (supported && !supported.has(current)) {
    return clampLevel(current, supported);
  }
  return undefined;
}

/**
 * Map llama-swappy model metadata to Pi model definitions. Disabled
 * models (enabled === false) are skipped: the server would refuse to
 * load them with 403 anyway.
 */
export function toPiModels(
  info: SwappyInfo,
  endpoint: string,
  providerId: string,
): Model<"openai-completions">[] {
  return (info.models ?? [])
    .filter(isModelEnabled)
    .map((m) => {
      const contextWindow = m.contextSize ?? DEFAULT_CONTEXT_WINDOW;
      // Capabilities: let Pi offer (and auto-clamp to) the effort
      // levels the server's chat template actually accepts. Non-reasoning
      // models never get a map — Pi offers them thinking-off only.
      const thinkingLevelMap =
        m.reasoning !== false ? buildThinkingLevelMap(m) : undefined;
      return {
        id: m.key,
        name: m.name ?? m.key,
        api: "openai-completions" as const,
        provider: providerId,
        baseUrl: endpoint,
        reasoning: m.reasoning ?? false,
        input: (m.input ?? ["text"]) as ("text" | "image")[],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow,
        maxTokens: m.maxTokens ?? Math.min(32768, Math.floor(contextWindow / 2)),
        ...(thinkingLevelMap ? { thinkingLevelMap } : {}),
      };
    });
}
