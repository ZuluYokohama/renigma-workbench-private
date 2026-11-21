export type EngineId = "layered" | "analysis" | "renigma" | "orbitlock" | "veriseam" | "spatial" | "planar";
export type Backend = "auto" | "cpu" | "gpu";
export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type DataRecord = Record<string, unknown>;

export type JobRequest = {
  engine: EngineId;
  operation: string;
  inputs: Record<string, string>;
  parameters: DataRecord;
  backend: Backend;
  device: number;
};

export type Job = {
  id: string;
  status: JobStatus;
  progress?: number | null;
  message?: string;
  engine?: EngineId;
  operation?: string;
  request?: JobRequest;
  result?: unknown;
  error?: unknown;
  artifacts?: unknown;
  created_at?: string;
  started_at?: string;
  finished_at?: string;
  backend?: string;
  effective_backend?: string;
};

export type Artifact = { name: string; path: string; size?: number; sha256?: string; media_type?: string };
export type Upload = { id?: string; path?: string; name?: string; preview?: unknown };
export type EngineCapability = {
  engine?: EngineId;
  label?: string;
  available?: boolean;
  operations?: unknown;
  backends?: unknown;
  reason?: string;
};
export type Device = { id: number; name: string; detail?: string; available: boolean };
export type CapabilityResponse = DataRecord & { engines?: unknown; devices?: unknown; version?: string };

export type Series = { name: string; values: Array<number | null>; color?: string };
export type Chart = { title: string; xLabel: string; yLabel: string; labels?: Array<number | string>; series: Series[]; playback?: boolean };
export type Graph = {
  nodes: Array<{ id: string; label: string }>;
  edges: Array<{ source: string; target: string; weight?: number }>;
  mode?: "relations";
};
export type Heatmap = { title: string; values: Array<Array<number | null>>; rows?: string[]; columns?: string[] };

export function record(value: unknown): DataRecord | undefined {
  return value !== null && typeof value === "object" && !Array.isArray(value) ? value as DataRecord : undefined;
}

export function num(value: unknown): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value !== "string" || !value.trim()) return null;
  const hex = /^([+-]?)0x([0-9a-f]+)(?:\.([0-9a-f]+))?p([+-]?\d+)$/i.exec(value);
  if (hex) {
    const fraction = hex[3] || "";
    const mantissa = parseInt(hex[2], 16) + (fraction ? parseInt(fraction, 16) / 16 ** fraction.length : 0);
    const n = (hex[1] === "-" ? -1 : 1) * mantissa * 2 ** Number(hex[4]);
    return Number.isFinite(n) ? n : null;
  }
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function text(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : typeof value === "number" ? String(value) : fallback;
}

export function formatNumber(value: unknown): string {
  const n = num(value);
  if (n === null) return "—";
  const mag = Math.abs(n);
  if (n !== 0 && (mag < 0.001 || mag >= 10_000_000)) return n.toExponential(2);
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 }).format(n);
}

export function formatBytes(size: number): string {
  const scale = size >= 1_048_576 ? 1_048_576 : size >= 1024 ? 1024 : 1;
  return (size / scale).toFixed(scale === 1 ? 0 : 1) + (scale === 1_048_576 ? " MiB" : scale === 1024 ? " KiB" : " B");
}

export function isActive(job: Pick<Job, "status">): boolean {
  return job.status === "queued" || job.status === "running";
}

export function errorText(value: unknown): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map(errorText).filter(Boolean).join("; ");
  const obj = record(value);
  if (!obj) return "";
  return errorText(obj.error ?? obj.message ?? obj.detail ?? obj.msg);
}
