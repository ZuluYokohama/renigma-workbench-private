import { useState } from "react";
import type { ReactNode } from "react";
import {
  ArrowDownToLine, ArrowUpRight, CircleAlert, ClipboardCheck, Cpu, FileArchive, FileCheck2, FileText, FolderOpen, LoaderCircle,
} from "lucide-react";
import { artifactUrl, artifacts, exportRun } from "./api";
import { HeatmapChart, LineChart, NetworkGraph, OutcomeChart, TrajectoryChart } from "./plots";
import type { Trajectory } from "./plots";
import { errorText, formatBytes, formatNumber, isActive, num, record, text } from "./types";
import type { Chart, DataRecord, Graph, Heatmap, Job, Upload } from "./types";

const safeWords: Record<string, string> = {
  q: "Position", p: "Momentum", G: "Gravitational constant", dt_sec: "Duration (s)",
  max_clock_error: "Max clock residual", clock_error: "Clock residual",
  final_index: "Final index", annualized_sharpe: "Annualized Sharpe", calmar_ratio: "Calmar ratio",
  min_pair_distance: "Minimum pair distance", pairs: "Pair interactions", achieved: "Achieved time",
};
const title = (key: string) => safeWords[key] || key.replaceAll("_", " ").replace(/^\w/, (c) => c.toUpperCase());
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const strings = (value: unknown): string[] => array(value).map((item) => text(item));
const numbers = (value: unknown): Array<number | null> => array(value).map(num);
const isScalar = (value: unknown): boolean => ["string", "number", "boolean"].includes(typeof value) || value === null;

function shortValue(value: unknown) {
  if (typeof value === "number") return formatNumber(value);
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "string") return value;
  return value === null ? "—" : JSON.stringify(value);
}

function RecordTable({ entries }: { entries: Array<[string, unknown]> }) {
  return <table className="record-table evidence-table">
    <tbody>{entries.map(([key, value]) => <tr key={key}><td>{title(key)}</td><td>{shortValue(value)}</td></tr>)}</tbody>
  </table>;
}

export function Preview({ uploads, source, sourceLabel, uploadEnabled, chooseUpload, info }: {
  uploads: Record<string, Upload>; source: "example" | "upload"; sourceLabel: string;
  uploadEnabled: boolean; chooseUpload: () => void; info: ReactNode;
}) {
  const selected = Object.values(uploads);
  if (source === "example" || !selected.length) {
    return <div className="empty-state">
      <div className="empty-icon"><FolderOpen size={26} strokeWidth={1.55} /></div>
      <h3>{source === "example" ? sourceLabel : "No file selected"}</h3>
      <p>{source === "example"
        ? "The engine loads this fixture when you start the run. Results identify the fixture and its provenance."
        : "Choose a file in Run setup to inspect its format and sample content."}</p>
      {source === "example" && uploadEnabled && <button type="button" className="text-button" onClick={chooseUpload}>Choose local files <ArrowUpRight size={14} /></button>}
    </div>;
  }
  return <div className="preview-panel">
    <div className="panel-heading"><h3>Selected inputs</h3>{info}</div>
    {selected.map((item, i) => {
      const obj = record(item.preview);
      const arrays = array(obj?.arrays);
      const keys = strings(obj?.keys);
      const lines = strings(obj?.lines);
      const bytes = num(obj?.bytes);
      return <section className="preview-table" key={item.id || i}>
        <h4>{item.name || "Imported input"}</h4>
        <p>{text(obj?.format, "File").toUpperCase()}{bytes !== null ? " · " + formatBytes(bytes) : ""}</p>
        {!!arrays.length && <table className="record-table"><thead><tr><th>Array</th><th>Shape</th></tr></thead>
          <tbody>{arrays.map((row, j) => {
            const field = record(row);
            return <tr key={j}><td>{text(field?.name)}</td><td>{strings(field?.shape).join(" × ")}</td></tr>;
          })}</tbody></table>}
        {!!keys.length && <p>Fields · {keys.join(", ")}</p>}
        {!!lines.length && <pre>{lines.map((line, j) => <span className="preview-line" key={j}>{line || " "}</span>)}</pre>}
      </section>;
    })}
  </div>;
}

function getGraph(summary: DataRecord): Graph | undefined {
  const channels = strings(summary.channels).filter(Boolean);
  const edges = array(summary.edges).flatMap((edge) => {
    if (Array.isArray(edge) && edge.length >= 2) return [{ source: text(edge[0]), target: text(edge[1]) }];
    return [];
  });
  if (channels.length && edges.length) return { nodes: channels.map((id) => ({ id, label: id })), edges };
  const levels = record(summary.levels);
  const relations = record(levels?.level1_relations);
  const relationGraph = record(relations?.relation_graph);
  const relationEntries = Object.entries(record(relationGraph?.relations) ?? {});
  const spans = Object.keys(record(relationGraph?.values) ?? {});
  const spanRelations = relationEntries.flatMap(([key, entry]) => {
    const [, relation = ""] = /^\d+:[^:]+:(.+)$/.exec(key) ?? [];
    const [source, target] = relation.split("->");
    const count = num(record(entry)?.edges);
    return source && target && count !== 0 ? [{ source, target, weight: count ?? undefined }] : [];
  });
  if (spans.length && spanRelations.length) {
    return { nodes: spans.map((id) => ({ id, label: id })), edges: spanRelations, mode: "relations" };
  }
  const blocks = array(relations?.blocks);
  const connectivity = blocks.flatMap((entry) => {
    const block = record(entry);
    const source = text(block?.src_stream ?? block?.src ?? block?.source);
    const target = text(block?.dst_stream ?? block?.dst ?? block?.target);
    const count = num(block?.n_edges ?? block?.count ?? block?.n);
    return source && target && source !== target && count !== 0 ? [{ source, target, weight: count ?? undefined }] : [];
  });
  if (connectivity.length) {
    const ids = [...new Set(connectivity.flatMap((e) => [e.source, e.target]))];
    return { nodes: ids.map((id) => ({ id, label: id })), edges: connectivity };
  }
  const tracks = record(record(levels?.level0_tuples)?.streams);
  return tracks && Object.keys(tracks).length
    ? { nodes: Object.keys(tracks).map((id) => ({ id, label: id })), edges: [] }
    : undefined;
}

function getHeatmaps(summary: DataRecord): Heatmap[] {
  const channels = strings(summary.channels ?? summary.streams);
  const plots: Heatmap[] = [];
  const affinity = array(summary.affinity).map(numbers).filter((r) => r.length);
  if (affinity.length) plots.push({ title: "Affinity matrix", values: affinity, rows: channels, columns: channels });
  const sectors = array((summary.sector_matrix ?? summary.sector_coupling ?? summary.sector_transfer_matrix)).map(numbers).filter((r) => r.length);
  if (sectors.length) plots.push({ title: "Sector transfer matrix", values: sectors });
  const equilibrium = array(summary.equilibrium_pull_heatmap ?? summary.equilibrium_pull_matrix ?? summary.pull_heatmap ?? summary.equilibrium_pull).map(numbers).filter((r) => r.length);
  if (equilibrium.length) plots.push({ title: "Equilibrium pull by period", values: equilibrium });
  return plots;
}

function getCharts(summary: DataRecord): Chart[] {
  const plots: Chart[] = [];
  const equity = numbers(summary.equity_curve);
  if (equity.length) plots.push({ title: "Walk-forward equity", xLabel: "Period", yLabel: "Index",
    series: [{ name: "Adaptive objective", values: equity }] });
  const fragility = numbers(summary.phase_fragility_series);
  if (fragility.length) plots.push({ title: "Phase fragility", xLabel: "Period", yLabel: "Score", series: [{ name: "Fragility", values: fragility }] });
  const levels = record(summary.levels);
  const snapshots = array(record(levels?.dynamics)?.graph_snapshots);
  const window = snapshots.map(record).find((snapshot) => array(snapshot?.energy).length > 1);
  if (window) plots.push({ title: "Relation energy", xLabel: "Relative primary axis", yLabel: "Window energy", playback: true,
    labels: numbers(window.t_mid_rel).map((n, i) => n ?? i), series: [{ name: text(window.src) + " → " + text(window.dst), values: numbers(window.energy) }] });
  const checkpoints = array(summary.checkpoints).map(record).filter((row): row is DataRecord => !!row);
  if (checkpoints.length > 1) {
    const measured = checkpoints.map((row) => {
      const requested = num(row.requested ?? row.requested_time);
      const achieved = num(row.achieved ?? row.time);
      return { requested, residual: requested !== null && achieved !== null ? achieved - requested : null };
    });
    if (measured.some((row) => row.residual !== null)) plots.push({ title: "Clock residual by checkpoint",
      xLabel: "Requested physical time", yLabel: "Achieved minus requested",
      labels: measured.map((row, i) => row.requested ?? i), series: [{ name: "Physical clock", values: measured.map((row) => row.residual) }] });
  }
  const rows = array(summary.hierarchy).map(record).filter((x): x is DataRecord => !!x);
  if (rows.length) plots.push({ title: "Graph hierarchy", xLabel: "Line-graph level", yLabel: "Count",
    labels: rows.map((row) => "L" + text(row.level)),
    series: [{ name: "Nodes", values: rows.map((row) => num(row.nodes)) }, { name: "Edges", values: rows.map((row) => num(row.edges)) }] });
  return plots;
}

function getTrajectory(summary: DataRecord): { paths: Trajectory; times: Array<number | null> } | undefined {
  const checkpoints = array(summary.checkpoints);
  if (checkpoints.length < 2) return;
  const paths: Trajectory = [[], [], []];
  const times = checkpoints.map((sample) => num(record(sample)?.achieved ?? record(sample)?.time));
  for (const sample of checkpoints) {
    const q = array(record(sample)?.q);
    for (let i = 0; i < paths.length; i++) {
      const point = array(q[i]);
      const x = num(point[0]);
      const y = num(point[1]);
      paths[i].push(x !== null && y !== null ? { x, y } : null);
    }
  }
  return { paths, times };
}

function RunEvidence({ job, result, summary }: { job: Job; result: DataRecord; summary: DataRecord }) {
  const [exporting, setExporting] = useState(false);
  const [out, setOut] = useState<{ message: string; url?: string } | null>(null);
  const [error, setError] = useState("");
  const files = artifacts(job.artifacts ?? result.artifacts);
  const hashes = record(job);
  const entries: Array<[string, unknown]> = [
    ["run_id", job.id], ["engine", job.engine ?? result.engine], ["operation", job.operation ?? result.operation],
    ["submitted", job.created_at], ["request_sha256", hashes?.request_sha256], ["input_hashes", hashes?.input_hashes],
    ["software_hashes", hashes?.software_hashes], ["method_settings", job.request?.parameters],
  ].filter((item): item is [string, unknown] => item[1] !== undefined) as Array<[string, unknown]>;
  async function download() {
    setExporting(true); setError("");
    try {
      const data = await exportRun(job.id);
      const path = data.url || (data.message.startsWith("/api/jobs/") ? data.message : undefined);
      setOut({ message: path ? "Run bundle ready." : data.message, url: path });
      if (path) {
        const anchor = document.createElement("a");
        anchor.href = path;
        anchor.download = "renigma-run-" + job.id + ".zip";
        anchor.click();
      }
    } catch (err) { setError((err as Error).message); }
    finally { setExporting(false); }
  }
  return <section className="evidence-panel">
    <div className="panel-heading"><h3>Run provenance</h3>
      <button className="secondary" onClick={() => void download()} disabled={exporting}>
        {exporting ? <LoaderCircle size={14} className="spin" /> : <FileArchive size={14} />}Export run bundle
      </button>
    </div>
    {error && <p className="alert" role="alert">{error}</p>}
    {out && <p className="muted" role="status">{out.message}{out.url && <> <a href={out.url} download>Download again</a></>}</p>}
    <div className="artifact-section"><RecordTable entries={entries} /></div>
    <div className="artifact-items">
      {files.map((file) => <div className="artifact-row" key={file.path}>
        <a href={artifactUrl(job.id, file.path)} className="text-button" download><ArrowDownToLine size={14} />{file.path.split("/").at(-1)}</a>
        {file.size !== undefined && <small>{formatBytes(file.size)}</small>}
      </div>)}
    </div>
    <details><summary>Artifact and result records</summary><pre>{JSON.stringify({ artifacts: files, summary }, null, 2).slice(0, 60_000)}</pre></details>
  </section>;
}

export function JobResults({ job, tab, onCancel, cancelling }: {
  job: Job; tab: "results" | "evidence"; onCancel: () => void; cancelling: boolean;
}) {
  if (isActive(job)) {
    const progress = num(job.progress);
    const pct = progress !== null ? Math.max(0, Math.min(100, progress <= 1 ? 100 * progress : progress)) : null;
    return <div className="empty-state" aria-live="polite">
      <div className="empty-icon"><LoaderCircle size={26} className="spin" /></div>
      <h3>{job.status === "queued" ? "Waiting for a worker" : "Run in progress"}</h3>
      <p>{job.message || "The workbench will show results as soon as the engine completes."}</p>
      <div className="progress-wrap" role="progressbar" aria-label="Run progress" aria-valuenow={pct ?? undefined}>
        <div className={"progress-bar" + (pct === null ? " indeterminate" : "")} style={pct === null ? {} : { width: pct + "%" }} />
      </div>
      <button type="button" className="secondary cancel" disabled={cancelling} onClick={onCancel}>{cancelling ? "Cancelling…" : "Cancel run"}</button>
    </div>;
  }
  if (job.status !== "completed") return <div className="empty-state" role="status">
    <div className="empty-icon"><CircleAlert size={25} /></div>
    <h3>{job.status === "cancelled" ? "Run cancelled" : "Run failed"}</h3>
    <p>{errorText(job.error) || job.message || "Open the worker log for details."}</p>
    {job.status === "failed" && <a className="secondary" href={artifactUrl(job.id, "worker.log")} download><FileText size={14} />Worker log</a>}
  </div>;

  const result = record(job.result) ?? {};
  const summary = record(result.summary) ?? result;
  if (tab === "evidence") return <RunEvidence key={job.id} job={job} result={result} summary={summary} />;
  const backend = record(result.backend);
  const used = text(backend?.used ?? job.effective_backend ?? job.backend, "Unspecified");
  const requested = text(backend?.requested ?? job.request?.backend);
  const precision = text(backend?.precision);
  const reason = text(backend?.reason);
  const chart = getCharts(summary);
  const heatmaps = getHeatmaps(summary);
  const graph = getGraph(summary);
  const trajectory = getTrajectory(summary);
  const outcomes = array(summary.trajectories).flatMap((entry) => {
    const row = record(entry);
    const point = array(row?.point);
    const x = num(point[0]);
    const y = num(point[1]);
    return x !== null && y !== null ? [{ x, y, label: text(row?.label, "Unclassified") }] : [];
  });
  const files = artifacts(job.artifacts ?? result.artifacts);
  const viewer = files.find((file) => file.name === "viewer" || file.path.endsWith("viewer.html"));
  const knownMetrics = [
    "rows", "samples", "sample_count", "steps", "max_clock_error", "min_pair_distance", "max_relative_energy_error",
    "final_index", "total_return_pct", "annualized_sharpe", "calmar_ratio", "max_drawdown_pct",
    "all_property_checks_hold", "template_coherence", "decision", "physical_time", "passed",
  ];
  const metrics = knownMetrics.flatMap((key): Array<[string, unknown]> => key in summary && isScalar(summary[key]) ? [[key, summary[key]]] : []);
  const scalarSummary = Object.entries(summary).filter(([key, v]) => !["synthetic", "label"].includes(key) && isScalar(v));
  const advanced = Object.entries(summary).filter(([key, value]) => !["synthetic", "label"].includes(key) && !isScalar(value) &&
    (Array.isArray(value) ? value.length < 18 : Object.keys(record(value) ?? {}).length <= 6));
  return <section className="result-panel">
    <div className="panel-heading">
      <h3>Run results</h3>
      {viewer && <a className="secondary" href={artifactUrl(job.id, viewer.path)} download><ArrowDownToLine size={14} />Download detailed viewer</a>}
    </div>
    <div className="backend-line"><Cpu size={15} /><strong>{used.toUpperCase()}</strong>
      {precision && <span>· {precision}</span>}{requested && <span>· Requested {requested}</span>}
      {!!text(backend?.name) && <span>· {text(backend?.name)}</span>}
    </div>
    {reason && <p className="form-hint">{reason}</p>}
    {(summary.synthetic === true || !!text(summary.label)) && <div className="run-source">
      <FileCheck2 size={14} /> {text(summary.label, "Synthetic fixture")}
    </div>}
    {!!metrics.length && <div className="result-grid">
      {metrics.slice(0, 8).map(([key, value]) => <div className="metric" key={key}><small>{title(key)}</small><strong>{shortValue(value)}</strong></div>)}
    </div>}
    {trajectory && <TrajectoryChart key={job.id} trajectory={trajectory.paths} times={trajectory.times} />}
    {!!outcomes.length && <OutcomeChart points={outcomes} />}
    {graph && <NetworkGraph graph={graph} />}
    {heatmaps.map((heatmap) => <HeatmapChart key={heatmap.title} heatmap={heatmap} />)}
    {chart.map((series) => <LineChart key={job.id + series.title} chart={series} />)}
    {!!scalarSummary.length && <details open={!metrics.length && !chart.length && !graph && !trajectory && !outcomes.length}>
      <summary>Summary values</summary><RecordTable entries={scalarSummary.slice(0, 30)} />
    </details>}
    {!!advanced.length && <details><summary>Further results</summary><pre>{JSON.stringify(Object.fromEntries(advanced), null, 2).slice(0, 30_000)}</pre></details>}
    {!scalarSummary.length && !advanced.length && !chart.length && !graph && !trajectory && !outcomes.length && <p className="muted"><ClipboardCheck size={14} />The engine returned artifacts for this run. Open Evidence to inspect them.</p>}
  </section>;
}
