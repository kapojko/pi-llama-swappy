/**
 * llama-swappy model catalog: the `GET /llama-swappy/info` payload, its
 * human-readable formatting for `/llama-swappy list` and `info`, and the
 * mapping of catalog entries to Pi model definitions.
 */
import type { Model } from "@earendil-works/pi-ai";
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
    const name = m.name && m.name !== m.key ? ` — ${m.name}` : "";
    const meta = bits.length ? ` (${bits.join(", ")})` : "";
    return `${marker} ${m.key}${name}${meta}`;
  });
  const header = label ? `${label} models:` : "llama-swappy models:";
  return [header, ...lines].join("\n");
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
      };
    });
}
