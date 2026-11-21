import type { Backend, CapabilityResponse, DataRecord, Device, EngineId, Job } from "./types";
import { num, record, text } from "./types";

export type Field = {
  name: string; label: string; type: "number" | "select" | "checkbox";
  options?: Array<[string, string]>; min?: number; max?: number; step?: string; help?: string;
};
type FileInput = { key: string; label: string; accept: string };

export type Workspace = {
  id: string; engine: EngineId; name: string; heading: string; tag: string; description: string;
  operations: Record<string, string>; files: FileInput[]; defaultOperation: string; defaults: DataRecord;
  sample: string; fields: Field[];
};

export const spaces: Workspace[] = [
  {
    id: "layered", engine: "layered", name: "Network engine", heading: "Network analysis",
    tag: "Relational signals",
    description: "Connect asynchronous measurements and see where their relationships change.",
    operations: { run: "Relational network" }, defaultOperation: "run",
    files: [{ key: "spec", label: "Channel specification", accept: ".json" }, { key: "data", label: "Measurements", accept: ".npz" }],
    sample: "Synthetic measurements with gaps",
    defaults: { example: "gaps", preset: "" },
    fields: [{ name: "preset", label: "Mode preset", type: "select",
      options: [["", "From specification"], ["clock_default", "Clock time"], ["index_default", "Selected index"]] }],
  },
  {
    id: "analysis", engine: "analysis", name: "Graph laboratory", heading: "Graph laboratory",
    tag: "Spectral & multiscale",
    description: "Inspect affinity, hierarchy, and changes across observation scales.",
    operations: { analyze: "Affinity and hierarchy", precision: "Partial correlation", diffusion: "Diffusion embedding",
      multiscale: "Multiscale comparison", hierarchy: "Line-graph hierarchy", sheaf: "Sheaf diagnostics", involvement: "Subsystem involvement" },
    defaultOperation: "analyze",
    files: [{ key: "data", label: "Sensor measurements", accept: ".csv,.las,.wits,.rec,.npz" }],
    sample: "Synthetic multichannel sensor trace",
    defaults: { affinity: "precision", ridge: 0.1, edge_threshold: 0.25, dimensions: 2 },
    fields: [
      { name: "affinity", label: "Affinity family", type: "select",
        options: [["precision", "Ridge partial correlation"], ["mi", "Mutual information"], ["geometry", "Adaptive geometry"], ["homology", "Persistent homology"]] },
      { name: "ridge", label: "Ridge strength", type: "number", min: 0.000001, step: "any" },
      { name: "edge_threshold", label: "Edge threshold", type: "number", min: 0, max: 1, step: "any" },
      { name: "dimensions", label: "Embedding dimensions", type: "number", min: 1, max: 10, step: "1" },
    ],
  },
  {
    id: "renigma", engine: "renigma", name: "Adaptive search", heading: "Adaptive search",
    tag: "ValueSearch",
    description: "Run a causal walk-forward comparison over a matrix of coupled returns.",
    operations: { walkforward: "Walk-forward analysis" }, defaultOperation: "walkforward",
    files: [{ key: "data", label: "Return matrix", accept: ".csv" }],
    sample: "Archived synthetic 26-stream returns",
    defaults: { objective: "sharpe_calmar", coupling_tier: 6 },
    fields: [
      { name: "objective", label: "Objective", type: "select",
        options: [["sharpe_calmar", "Sharpe and Calmar"], ["bottleneck_spread", "Bottleneck spread"], ["rotational_lead", "Rotational lead"], ["tail_shield", "Tail shield"]] },
      { name: "coupling_tier", label: "Coupling tier", type: "select", options: Array.from({ length: 6 }, (_, i) => [String(i + 1), "Tier " + (i + 1)]) },
    ],
  },
  {
    id: "orbitlock", engine: "renigma", name: "OrbitLock", heading: "OrbitLock",
    tag: "Cislunar propagation",
    description: "Propagate the built-in cislunar state through a specified physical interval.",
    operations: { orbitlock: "Cislunar probe" }, defaultOperation: "orbitlock", files: [],
    sample: "Archived cislunar probe state", defaults: { dt_sec: 3600 },
    fields: [{ name: "dt_sec", label: "Duration in seconds", type: "number", min: 0.001, step: "any" }],
  },
  {
    id: "veriseam", engine: "renigma", name: "VeriSeam", heading: "VeriSeam",
    tag: "Integrity diagnostics",
    description: "Inspect the native gate decision on a predefined integrity fixture.",
    operations: { veriseam: "Integrity probe" }, defaultOperation: "veriseam", files: [],
    sample: "Archived text-integrity probe", defaults: { paraphrase_attack: true },
    fields: [{ name: "paraphrase_attack", label: "Include paraphrased test variant", type: "checkbox" }],
  },
  {
    id: "spatial", engine: "spatial", name: "Spatial dynamics", heading: "Spatial dynamics",
    tag: "Three-body · 3D",
    description: "Follow the Cartesian, KS, and LogH handoffs on a shared physical clock.",
    operations: { run: "Integrate an orbit" }, defaultOperation: "run",
    files: [{ key: "data", label: "Positions and momenta", accept: ".json" }],
    sample: "Frozen spatial fixture", defaults: { selector: "geometry", steps: 400, trace: true },
    fields: [{ name: "selector", label: "Chart selector", type: "select",
        options: [["geometry", "Geometry"], ["conditional", "Conditional Julia"], ["radius", "Radius"], ["full", "Always-on Julia"], ["cartesian", "Cartesian"]] },
      { name: "steps", label: "Macrosteps", type: "number", min: 1, step: "1" },
      { name: "trace", label: "Retain trajectory checkpoints", type: "checkbox" }],
  },
  {
    id: "planar", engine: "planar", name: "Planar dynamics", heading: "Planar dynamics",
    tag: "Three-body · 2D",
    description: "Run a planar initial-condition ensemble or test the Levi-Civita close-pass fixture.",
    operations: { run: "Integrate an ensemble", verify: "Verify the CUDA close-pass fixture" }, defaultOperation: "run",
    files: [{ key: "data", label: "Initial-condition points", accept: ".csv" }],
    sample: "Built-in sample of initial conditions", defaults: { coordinates: "levi-civita", horizon: 5 },
    fields: [{ name: "coordinates", label: "Coordinates", type: "select", options: [["levi-civita", "Levi-Civita"], ["edge", "Cartesian edge"]] },
      { name: "horizon", label: "Physical horizon", type: "number", min: 0.01, step: "any" }],
  },
];

export function getWorkspace(job: Job): Workspace | undefined {
  const op = job.operation ?? job.request?.operation;
  const engine = job.engine ?? job.request?.engine;
  return spaces.find((space) => space.engine === engine && op && op in space.operations)
    ?? spaces.find((space) => space.engine === engine);
}

export function operationsFor(space: Workspace, capabilities: CapabilityResponse | null): Array<[string, string]> {
  const opList = record(capabilities?.engines)?.[space.engine];
  const entry = record(opList);
  const detected = Array.isArray(opList) ? opList : Array.isArray(entry?.operations) ? entry.operations : null;
  return Object.entries(space.operations).filter(([key]) => !detected || detected.includes(key));
}

export function devicesFrom(capabilities: CapabilityResponse | null): Device[] {
  const gpu = record(capabilities?.gpu);
  const list = gpu?.devices ?? capabilities?.devices;
  if (!Array.isArray(list)) return [];
  return list.flatMap((item, index) => {
    const device = record(item);
    if (!device) return [];
    return [{
      id: num(device.id ?? device.index ?? device.device) ?? index,
      name: text(device.name ?? device.label, "GPU " + index),
      detail: text(device.compute_capability ?? device.detail),
      available: device.available !== false && device.usable !== false,
    }];
  });
}

export const backendTitle: Record<Backend, string> = { auto: "Auto", cpu: "CPU", gpu: "Require GPU" };

export function operationFields(space: Workspace, operation: string): Field[] {
  if (space.id === "analysis") {
    if ((operation === "analyze" || operation === "hierarchy")) return space.fields.filter((f) => f.name !== "dimensions");
    if (operation === "precision") return space.fields.filter((f) => f.name === "ridge");
    if (operation === "diffusion") return space.fields.filter((f) => f.name !== "edge_threshold");
    return [];
  }
  return operation === "verify" ? [] : space.fields;
}
