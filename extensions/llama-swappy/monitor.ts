/**
 * llama-swappy hardware monitor: client for the
 * `GET /llama-swappy/monitor` endpoint (llama-swappy ≥ 1.5) and the table
 * formatting used by `/llama-swappy monitor`.
 *
 * Types mirror llama-swappy's internal/monitor package; fields a platform
 * or driver does not provide are omitted by the server. Fan telemetry
 * (stable `id`, AMD `fanPct` duty, `fanRpmDelta`, and the read-time
 * `fanDay`/`fanWeek` switch/spin statistics) appeared in llama-swappy 1.14.
 * The unified `disks` array (name + `kind` + temperature + throughput,
 * replacing `nvmes`) appeared in llama-swappy 1.17. The CPU model name
 * and the disk product model (`model`) appeared in llama-swappy 1.18.
 */
import { MONITOR_PATH, controlUrl, requestSignal } from "./config.ts";

export interface MonitorGPU {
  index: number;
  /** Stable identity (AMD unique_id else PCI slot; NVML UUID), ≥ 1.14. */
  id?: string;
  name?: string;
  tempC?: number;
  junctionTempC?: number;
  memTempC?: number;
  utilPct?: number;
  vramUsedMiB?: number;
  vramTotalMiB?: number;
  powerW?: number;
  fanRpm?: number;
  fanPct?: number;
  /** |Δrpm| vs the previous sample — the fan-sweep witness, ≥ 1.14. */
  fanRpmDelta?: number;
  smClkMHz?: number;
  smClkMaxMHz?: number;
  memClkMHz?: number;
  memClkMaxMHz?: number;
}

/** CPU state. `name` is the processor model string (≥ 1.18). */
export interface MonitorCPU {
  name?: string;
  utilPct?: number;
  tempC?: number;
}

export interface MonitorRAM {
  usedMiB?: number;
  totalMiB?: number;
  swapUsedMiB?: number;
  swapTotalMiB?: number;
}

/** One disk device. `kind` is the interface family: "nvme", "sata" or
 * "unknown" (≥ 1.17). `model` is the product name (≥ 1.18).
 * `rotational` (HDD vs SSD) is reported where the platform knows it. */
export interface MonitorDisk {
  name: string;
  kind: string;
  /** Product model, e.g. "Samsung SSD 870 EVO 1TB" (≥ 1.18). */
  model?: string;
  tempC?: number;
  rotational?: boolean;
  readBps?: number;
  writeBps?: number;
}

export interface MonitorSample {
  ts?: string;
  gpus?: MonitorGPU[];
  cpu?: MonitorCPU;
  ram?: MonitorRAM;
  disks?: MonitorDisk[];
  model?: string;
}

/**
 * Per-GPU fan activity over a statistics window, computed by the server
 * at read time (never written to the JSONL log).
 */
export interface FanStats {
  index: number;
  id?: string;
  /** 0 <-> nonzero rpm transitions between consecutive samples. */
  switches?: number;
  /** Time-weighted total spinning seconds. */
  fanOnSeconds?: number;
}

/** The JSON body served by the monitor endpoint. */
export interface MonitorStatus {
  enabled: boolean;
  reason?: string;
  now?: MonitorSample;
  avgMinute?: MonitorSample;
  maxDay?: MonitorSample;
  maxWeek?: MonitorSample;
  fanDay?: FanStats[];
  fanWeek?: FanStats[];
  historyAvailable?: boolean;
}

/** Fetch the hardware monitoring status (llama-swappy ≥ 1.5). */
export async function fetchSwappyMonitor(
  endpoint: string,
  apiKey: string | undefined,
  signal: AbortSignal,
): Promise<MonitorStatus> {
  const url = controlUrl(endpoint, MONITOR_PATH);
  const response = await fetch(url, {
    signal: requestSignal(signal),
    headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : undefined,
  });
  if (response.status === 404) {
    throw new Error(
      `server does not provide /llama-swappy/monitor (llama-swappy < 1.5?)`,
    );
  }
  if (!response.ok) {
    throw new Error(`GET ${url} failed: ${response.status} ${response.statusText}`);
  }
  const data = (await response.json()) as MonitorStatus;
  if (typeof data.enabled !== "boolean") {
    throw new Error(`Unexpected /llama-swappy/monitor response: no "enabled" flag`);
  }
  return data;
}

// ----------------------------------------------------------------------
// Table formatting
//
// The four samples (now / avgMinute / maxDay / maxWeek) are joined into
// one table: rows are metrics grouped into device sections, columns are
// the four samples. Aggregate rows are matched to a section by the GPU's
// stable id (falling back to the index) — pairing samples into rows is
// the server's job, the extension only joins the result.

const COLUMN_TITLES = ["now", "1-min avg", "day max", "week max"];

interface MetricRow {
  label: string;
  /** One cell per column: now, 1-min avg, day max, week max. */
  cells: (string | undefined)[];
}

interface Section {
  title: string;
  rows: MetricRow[];
}

/** Plain integers, so server-side floats (e.g. fan duty 44.705882...) never leak through. */
function fmtInt(v: number | undefined): string | undefined {
  return v === undefined ? undefined : `${Math.round(v)}`;
}
function fmtDeg(v: number | undefined): string | undefined {
  return v === undefined ? undefined : `${Math.round(v)}°C`;
}
function fmtPct(v: number | undefined): string | undefined {
  return v === undefined ? undefined : `${Math.round(v)}%`;
}
function fmtGiB(mib: number | undefined): string | undefined {
  return mib === undefined ? undefined : (mib / 1024).toFixed(1);
}
function fmtWatt(v: number | undefined): string | undefined {
  return v === undefined ? undefined : `${Math.round(v)} W`;
}
function fmtMbps(bps: number | undefined): string | undefined {
  if (bps === undefined) return undefined;
  const mbps = bps / 1e6;
  return mbps >= 100 ? `${Math.round(mbps)}` : mbps.toFixed(1);
}
/** Fan-on seconds as "54m" / "5h16m". */
function fmtOnTime(seconds: number | undefined): string | undefined {
  if (seconds === undefined) return undefined;
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.round((total % 3600) / 60);
  return h > 0 ? `${h}h${m}m` : `${m}m`;
}

/** Match an aggregate row to a reference GPU: by stable id first, then index. */
function matchGpu(
  pool: MonitorGPU[] | undefined,
  ref: MonitorGPU,
): MonitorGPU | undefined {
  if (!pool || pool.length === 0) return undefined;
  if (ref.id !== undefined) {
    const byId = pool.find((g) => g.id === ref.id);
    if (byId) return byId;
  }
  return pool.find((g) => g.index === ref.index);
}

/** Match a fan-stats row the same way (FanStats carry no name). */
function matchFan(
  pool: FanStats[] | undefined,
  ref: MonitorGPU,
): FanStats | undefined {
  if (!pool || pool.length === 0) return undefined;
  if (ref.id !== undefined) {
    const byId = pool.find((f) => f.id === ref.id);
    if (byId) return byId;
  }
  return pool.find((f) => f.index === ref.index);
}

type GpuSamples = [
  MonitorGPU | undefined,
  MonitorGPU | undefined,
  MonitorGPU | undefined,
  MonitorGPU | undefined,
];

function gpuSection(
  ref: MonitorGPU,
  samples: GpuSamples,
  fanDay?: FanStats,
  fanWeek?: FanStats,
): Section {
  const [now, avg, day, week] = samples;
  const rows: MetricRow[] = [];
  const add = (label: string, pick: (g: MonitorGPU | undefined) => string | undefined) => {
    const cells = [now, avg, day, week].map((g) => pick(g));
    if (cells.some((c) => c !== undefined)) rows.push({ label, cells });
  };

  add("temp edge", (g) => fmtDeg(g?.tempC));
  add("temp junction", (g) => fmtDeg(g?.junctionTempC));
  add("temp memory", (g) => fmtDeg(g?.memTempC));
  add("util", (g) => fmtPct(g?.utilPct));
  const vramTotal = [now, avg, day, week]
    .map((g) => g?.vramTotalMiB)
    .find((v) => v !== undefined);
  add(
    vramTotal !== undefined ? `VRAM used (of ${fmtGiB(vramTotal)} GiB)` : "VRAM used (GiB)",
    (g) => fmtGiB(g?.vramUsedMiB),
  );
  add("power", (g) => fmtWatt(g?.powerW));
  add("fan rpm", (g) => fmtInt(g?.fanRpm));
  add("fan duty", (g) => fmtPct(g?.fanPct));
  add("fan Δrpm", (g) => fmtInt(g?.fanRpmDelta));
  // Fan activity over the statistics windows (no now / 1-min values exist).
  const fanWindowRows: MetricRow[] = [
    {
      label: "fan switches",
      cells: [undefined, undefined, fmtInt(fanDay?.switches), fmtInt(fanWeek?.switches)],
    },
    {
      label: "fan on time",
      cells: [undefined, undefined, fmtOnTime(fanDay?.fanOnSeconds), fmtOnTime(fanWeek?.fanOnSeconds)],
    },
  ];
  for (const r of fanWindowRows) {
    if (r.cells.some((c) => c !== undefined)) rows.push(r);
  }
  add("clk sm / max (MHz)", (g) =>
    g?.smClkMHz === undefined ? undefined : `${g.smClkMHz}/${g.smClkMaxMHz ?? "?"}`,
  );
  add("clk mem / max (MHz)", (g) =>
    g?.memClkMHz === undefined ? undefined : `${g.memClkMHz}/${g.memClkMaxMHz ?? "?"}`,
  );

  const name = ref.name?.trim() ? ` ${ref.name}` : "";
  return { title: `GPU ${ref.index}${name}`, rows };
}

function cpuSection(samples: [MonitorCPU? , MonitorCPU?, MonitorCPU?, MonitorCPU?]): Section | undefined {
  const [now, avg, day, week] = samples;
  const rows: MetricRow[] = [];
  const add = (label: string, pick: (c: MonitorCPU | undefined) => string | undefined) => {
    const cells = [now, avg, day, week].map((c) => pick(c));
    if (cells.some((v) => v !== undefined)) rows.push({ label, cells });
  };
  add("util", (c) => fmtPct(c?.utilPct));
  add("temp", (c) => fmtDeg(c?.tempC));
  // The model name is a stable device property; it is only carried by
  // the live sample, so take the first non-empty one across columns.
  const name = [now, avg, day, week]
    .map((c) => c?.name?.trim())
    .find((n) => n !== undefined && n !== "");
  return rows.length > 0 ? { title: name ? `CPU ${name}` : "CPU", rows } : undefined;
}

function ramSection(samples: [MonitorRAM?, MonitorRAM?, MonitorRAM?, MonitorRAM?]): Section | undefined {
  const [now, avg, day, week] = samples;
  const all = [now, avg, day, week];
  const total = all.map((r) => r?.totalMiB).find((v) => v !== undefined);
  const swapTotal = all.map((r) => r?.swapTotalMiB).find((v) => v !== undefined);
  const rows: MetricRow[] = [];
  const usedCells = all.map((r) => fmtGiB(r?.usedMiB));
  const swapCells = all.map((r) => fmtGiB(r?.swapUsedMiB));
  if (usedCells.some((c) => c !== undefined)) {
    rows.push({
      label: total !== undefined ? `used (of ${fmtGiB(total)} GiB)` : "used (GiB)",
      cells: usedCells,
    });
  }
  if (swapCells.some((c) => c !== undefined)) {
    rows.push({
      label: swapTotal !== undefined ? `swap (of ${fmtGiB(swapTotal)} GiB)` : "swap (GiB)",
      cells: swapCells,
    });
  }
  return rows.length > 0 ? { title: "RAM", rows } : undefined;
}

function diskSections(
  samples: [MonitorSample?, MonitorSample?, MonitorSample?, MonitorSample?],
): Section[] {
  const [now, avg, day, week] = samples;
  const names: string[] = [];
  for (const s of [now, avg, day, week]) {
    for (const d of s?.disks ?? []) {
      if (!names.includes(d.name)) names.push(d.name);
    }
  }
  const sections: Section[] = [];
  for (const name of names) {
    const cells = [now, avg, day, week].map((s) => s?.disks?.find((d) => d.name === name));
    const rows: MetricRow[] = [];
    const add = (label: string, pick: (d: MonitorDisk | undefined) => string | undefined) => {
      const cs = cells.map((d) => pick(d));
      if (cs.some((v) => v !== undefined)) rows.push({ label, cells: cs });
    };
    // The kind and the rotational flag are stable device properties; the
    // "now" column carries them.
    add("type", (d) => (d?.kind === undefined ? undefined : d.kind === "unknown" ? d.kind : `${d.kind}${d.rotational === true ? " (hdd)" : d.rotational === false ? " (ssd)" : ""}`));
    add("temp", (d) => fmtDeg(d?.tempC));
    add("read (MB/s)", (d) => fmtMbps(d?.readBps));
    add("write (MB/s)", (d) => fmtMbps(d?.writeBps));
    // The product model is a stable device property (carried by every
    // sample that reported the disk); take the first non-empty one.
    const model = cells
      .map((d) => d?.model?.trim())
      .find((m) => m !== undefined && m !== "");
    if (rows.length > 0) sections.push({ title: model ? `${name} ${model}` : name, rows });
  }
  return sections;
}

/** Render sections as an aligned table: labels left, values right. */
function renderTable(sections: Section[]): string {
  const data = sections.filter((s) => s.rows.length > 0);
  if (data.length === 0) return "";
  let maxLabel = 0;
  const colW = [0, 0, 0, 0];
  for (const s of data) {
    for (const r of s.rows) {
      maxLabel = Math.max(maxLabel, r.label.length);
      r.cells.forEach((c, i) => {
        if (c !== undefined) colW[i] = Math.max(colW[i], c.length);
      });
    }
  }
  COLUMN_TITLES.forEach((t, i) => {
    colW[i] = Math.max(colW[i], t.length);
  });
  const labelW = maxLabel + 2;
  const renderCells = (cells: (string | undefined)[]) =>
    cells.map((c, i) => (c ?? "—").padStart(colW[i])).join("  ");
  const lines: string[] = [" ".repeat(labelW) + renderCells(COLUMN_TITLES)];
  for (const s of data) {
    lines.push(s.title);
    for (const r of s.rows) {
      lines.push(`  ${r.label.padEnd(labelW)}${renderCells(r.cells)}`);
    }
  }
  return lines.join("\n");
}

/** Format one enabled monitor status into a human-readable block. */
export function formatMonitorBlock(status: MonitorStatus): string {
  const now = status.now;
  if (!now) return "monitoring enabled but no sample yet";

  // Sections are driven by the live sample's GPUs (falling back to the
  // day maxima when it has none); aggregate rows are joined by stable
  // id, then by index.
  const refs =
    now.gpus && now.gpus.length > 0
      ? now.gpus
      : status.maxDay?.gpus ?? status.maxWeek?.gpus ?? [];
  const sections: Section[] = refs.map((ref) =>
    gpuSection(
      ref,
      [
        ref,
        matchGpu(status.avgMinute?.gpus, ref),
        matchGpu(status.maxDay?.gpus, ref),
        matchGpu(status.maxWeek?.gpus, ref),
      ],
      matchFan(status.fanDay, ref),
      matchFan(status.fanWeek, ref),
    ),
  );
  const cpu = cpuSection([
    now.cpu,
    status.avgMinute?.cpu,
    status.maxDay?.cpu,
    status.maxWeek?.cpu,
  ]);
  if (cpu) sections.push(cpu);
  const ram = ramSection([
    now.ram,
    status.avgMinute?.ram,
    status.maxDay?.ram,
    status.maxWeek?.ram,
  ]);
  if (ram) sections.push(ram);
  sections.push(
    ...diskSections([now, status.avgMinute, status.maxDay, status.maxWeek]),
  );

  const parts = [`model: ${now.model || "idle"}`];
  const table = renderTable(sections);
  if (table) parts.push(table);
  return parts.join("\n\n");
}
