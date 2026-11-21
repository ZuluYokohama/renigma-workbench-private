import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  ArrowDownToLine, ArrowRight, Binary, Boxes, ChartNoAxesCombined, ChevronDown, ChevronRight,
  CircleCheck, CircleDot, CircleX, Cpu, FileInput, FolderOpen, GitGraph, Layers, ListFilter, LoaderCircle,
  Orbit, Play, RefreshCw, ShieldCheck, Upload as UploadIcon, Waypoints, X,
} from "lucide-react";
import { capabilities, cancelJob, getJob, listJobs, runJob, uploadFile } from "./api";
import { JobResults, Preview } from "./results";
import { backendTitle, devicesFrom, getWorkspace, operationFields, operationsFor, spaces } from "./workspaces";
import type { Workspace } from "./workspaces";
import { errorText, formatBytes, isActive, num, record, text } from "./types";
import type { Backend, CapabilityResponse, DataRecord, Job, Upload } from "./types";

const icons = [GitGraph, Waypoints, ChartNoAxesCombined, Orbit, ShieldCheck, Boxes, Binary];
const statuses = { queued: "Queued", running: "Running", completed: "Complete", failed: "Failed", cancelled: "Cancelled" };
type Tab = "results" | "preview" | "evidence";

function elapsed(job: Job) {
  const value = num(record(job)?.elapsed_seconds);
  return value === null ? "" : (value < 1 ? Math.round(value * 1000) + " ms" : value.toFixed(value < 10 ? 2 : 1) + " s");
}

function JobMark({ job }: { job: Job }) {
  if (isActive(job)) return <LoaderCircle size={15} className="spin" aria-hidden="true" />;
  if (job.status === "completed") return <CircleCheck size={15} aria-hidden="true" />;
  if (job.status === "failed") return <CircleX size={15} aria-hidden="true" />;
  return <CircleDot size={15} aria-hidden="true" />;
}

function Navigation({ space, choose, jobs, open, current, online, status }: {
  space: Workspace; choose: (index: number) => void; jobs: Job[]; open: (job: Job) => void;
  current?: string; online: boolean; status: string;
}) {
  const [showAll, setShowAll] = useState(false);
  return <aside className="sidebar" aria-label="Workbench navigation">
    <a className="brand" href="#workbench">
      <span className="brand-mark"><Layers size={20} strokeWidth={1.75} aria-hidden="true" /></span>
      <span>Renigma<span className="brand-subtitle">Workbench</span></span>
    </a>
    <nav>
      {[["Analysis", 0, 3], ["Experiments", 3, 7]].map(([label, first, last]) =>
        <div className="nav-group" key={label}>
          <h2>{label}</h2>
          {spaces.slice(Number(first), Number(last)).map((item, offset) => {
            const index = Number(first) + offset;
            const Icon = icons[index];
            return <button key={item.id} className={"nav-link " + (space.id === item.id ? "selected" : "")}
              aria-current={space.id === item.id ? "page" : undefined} onClick={() => choose(index)}>
              <Icon size={17} strokeWidth={1.75} aria-hidden="true" />
              <span>{item.name}</span>
            </button>;
          })}
        </div>
      )}
    </nav>
    <div className="history">
      <div className="history-heading"><h2>Recent runs</h2><ListFilter size={14} aria-hidden="true" /></div>
      {!jobs.length && <p>Runs appear here after submission.</p>}
      {jobs.slice(0, showAll ? 20 : 5).map((job) => <button key={job.id} title={job.id}
        className={"history-row " + job.status + (current === job.id ? " selected" : "")} onClick={() => open(job)}>
        <JobMark job={job} />
        <span>{getWorkspace(job)?.name || job.engine || "Run"}<small>{statuses[job.status]}{elapsed(job) ? " · " + elapsed(job) : ""}</small></span>
      </button>)}
      {jobs.length > 5 && <button className="history-more" onClick={() => setShowAll(!showAll)}>{showAll ? "Show fewer" : "Show recent history"}</button>}
    </div>
    <div className="sidebar-footer"><span className={"service-dot " + (online ? "online" : "")} />{status}</div>
  </aside>;
}

function InputFile({ label, accept, upload, uploading, onSelect, onClear }: {
  label: string; accept: string; upload?: Upload; uploading: boolean;
  onSelect: (file: File) => void; onClear: () => void;
}) {
  if (upload) return <div className="file-state">
    <FileInput size={19} aria-hidden="true" />
    <span><strong title={upload.name}>{upload.name || label}</strong><small>{label}</small></span>
    <button type="button" className="icon-button" aria-label={"Remove " + label} onClick={onClear}><X size={16} /></button>
  </div>;
  return <label className="upload-box">
    {uploading ? <LoaderCircle size={19} className="spin" /> : <UploadIcon size={19} />}
    <span><strong>{uploading ? "Reading " + label.toLowerCase() + "…" : label}</strong>
      <small>{accept.toUpperCase().split(",").join(" · ")}</small></span>
    <input type="file" accept={accept} aria-label={label} disabled={uploading}
      onChange={(event) => { const file = event.target.files?.[0]; if (file) onSelect(file); }} />
  </label>;
}

function InputSummary({ uploads }: { uploads: Record<string, Upload> }) {
  const sizes = Object.values(uploads).map((item) => num(record(item.preview)?.bytes)).filter((n): n is number => n !== null);
  if (!sizes.length) return null;
  return <span>{formatBytes(sizes.reduce((a, b) => a + b, 0))} selected</span>;
}

export default function App() {
  const [spaceIndex, setSpaceIndex] = useState(0);
  const scope = useRef(0);
  const space = spaces[spaceIndex];
  const Icon = icons[spaceIndex];
  const [config, setConfig] = useState<DataRecord>(space.defaults);
  const [operation, setOperation] = useState(space.defaultOperation);
  const [backend, setBackend] = useState<Backend>("auto");
  const [device, setDevice] = useState(0);
  const [caps, setCaps] = useState<CapabilityResponse | null>(null);
  const [connection, setConnection] = useState<"connecting" | "online" | "offline">("connecting");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [active, setActive] = useState<Job | null>(null);
  const [uploads, setUploads] = useState<Record<string, Upload>>({});
  const [reading, setReading] = useState("");
  const [source, setSource] = useState<"example" | "upload">("example");
  const [tab, setTab] = useState<Tab>("results");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [advanced, setAdvanced] = useState(false);
  const ops = operationsFor(space, caps);
  const devices = devicesFrom(caps);
  const fields = operationFields(space, operation);
  const showInputs = space.files.length > 0 && operation !== "verify";
  const sheafInput = space.engine === "analysis" && operation === "sheaf";
  const activeId = active?.id;
  const activeIsRunning = active ? isActive(active) : false;
  const requestedGpu = backend === "gpu";
  const gpuAvailable = devices.some((item) => item.available);
  const gpuInfo = record(caps?.gpu);
  const accelerated = record(gpuInfo?.operations) ?? record(gpuInfo?.supported_operations);
  const supportedOps = accelerated?.[space.engine] ?? (space.id === "analysis" ? gpuInfo?.analysis_operations : undefined);
  const allowGpu = Array.isArray(supportedOps) ? supportedOps.includes(operation) : (space.id === "planar" || (space.id === "analysis" && ["precision", "diffusion"].includes(operation)));

  function choose(index: number) {
    if (index === spaceIndex) return;
    scope.current++;
    const next = spaces[index];
    setSpaceIndex(index);
    setConfig({ ...next.defaults });
    setOperation(next.defaultOperation);
    setUploads({});
    setReading("");
    setSource("example");
    setActive(null);
    setBackend("auto");
    setTab("results");
    setError("");
    setAdvanced(false);
  }

  useEffect(() => {
    let alive = true;
    setConnection("connecting");
    void capabilities().then((data) => {
      if (!alive) return;
      setCaps(data);
      setConnection("online");
      const first = devicesFrom(data).find((item) => item.available);
      if (first) setDevice(first.id);
    }).catch(() => { if (alive) setConnection("offline"); });
    return () => { alive = false; };
  }, [refresh]);

  const reloadJobs = useCallback(async () => {
    try { setJobs(await listJobs()); } catch { /* Backend connection status is shown separately. */ }
  }, []);

  useEffect(() => {
    if (connection !== "online") return;
    void reloadJobs();
    const timer = window.setInterval(reloadJobs, 3400);
    return () => window.clearInterval(timer);
  }, [connection, reloadJobs]);

  useEffect(() => {
    if (!activeId || !activeIsRunning) return;
    let alive = true;
    const tick = async () => {
      try {
        const current = await getJob(activeId);
        if (alive) setActive((last) => last?.id === activeId ? current : last);
        if (!isActive(current)) void reloadJobs();
      } catch (e) {
        if (alive) setError(errorText((e as Error).message));
      }
    };
    const timer = window.setInterval(tick, 850);
    return () => { alive = false; window.clearInterval(timer); };
  }, [activeId, activeIsRunning, reloadJobs]);

  function openJob(job: Job) {
    const detected = getWorkspace(job);
    if (detected) {
      const index = spaces.indexOf(detected);
      choose(index);
      if (job.operation && job.operation in detected.operations) setOperation(job.operation);
    }
    setActive(job);
    setTab("results");
    setError("");
    void getJob(job.id).then((current) => {
      setActive((last) => last?.id === current.id ? current : last);
    }).catch(() => {});
  }

  async function upload(key: string, file: File) {
    const selectedScope = scope.current;
    setError("");
    setReading(key);
    try {
      const response = await uploadFile(file);
      if (selectedScope !== scope.current) return;
      setUploads((last) => ({ ...last, [key]: response }));
      setTab("preview");
    } catch (err) {
      if (selectedScope === scope.current) setError((err as Error).message);
    } finally {
      if (selectedScope === scope.current) setReading("");
    }
  }

  async function launch(event: FormEvent) {
    event.preventDefault();
    setError("");
    if (busy || reading || !operation) return;
    const inputs: Record<string, string> = {};
    if (source === "upload" && showInputs) {
      for (const item of space.files) {
        const path = uploads[item.key]?.path;
        if (!path) { setError("Select " + item.label.toLowerCase() + " before starting this run."); return; }
        inputs[item.key] = path;
      }
    }
    setBusy(true);
    const selectedScope = scope.current;
    try {
      const parameters: DataRecord = {};
      const relevant = new Set(fields.map((field) => field.name));
      if (space.id === "layered" && !Object.keys(inputs).length) relevant.add("example");
      for (const [name, value] of Object.entries(config)) {
        if (relevant.has(name) && value !== "") parameters[name] = value;
      }
      const job = await runJob({ engine: space.engine, operation, inputs, parameters, backend, device });
      if (selectedScope === scope.current) {
        setActive(job);
        setTab("results");
      }
      void reloadJobs();
    } catch (err) {
      if (selectedScope === scope.current) setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    if (!active || cancelling) return;
    setCancelling(true);
    try {
      await cancelJob(active.id);
      const job = await getJob(active.id);
      setActive((previous) => previous?.id === job.id ? job : previous);
      void reloadJobs();
    } catch (err) { setError((err as Error).message); }
    finally { setCancelling(false); }
  }

  function updateParam(name: string, value: unknown) {
    setConfig((last) => ({ ...last, [name]: value }));
  }

  const sourceLabel = operation === "verify" ? "Built-in CUDA close-pass fixture" : sheafInput ? "Synthetic process paths" : space.sample;
  const version = text(caps?.version);
  const status = connection === "online" ? "Local service connected" : connection === "connecting" ? "Connecting to local service" : "Local service disconnected";

  return <div className="desktop">
    <a href="#workbench" className="skip-link">Skip to workbench</a>
    <Navigation space={space} choose={choose} jobs={jobs} open={openJob} current={activeId} online={connection === "online"} status={status} />
    <main id="workbench" className="main">
      <header className="toolbar">
        <div className="trail"><span>Workspace</span><ChevronRight size={14} aria-hidden="true" /><strong>{space.name}</strong></div>
        <div className="toolbar-right">
          {gpuAvailable && <span className="device-chip" title="CUDA device detected"><Cpu size={15} aria-hidden="true" />{devices.find((item) => item.available)?.name}</span>}
          {version && <span className="version">v{version}</span>}
          <button className="icon-button" aria-label="Refresh workbench connection" title="Refresh connection" onClick={() => setRefresh((v) => v + 1)}><RefreshCw size={16} /></button>
        </div>
      </header>
      <div className="content">
        <header className="workspace-heading">
          <div className="workspace-icon"><Icon size={26} strokeWidth={1.65} aria-hidden="true" /></div>
          <div><div className="eyebrow">{space.tag}</div><h1>{space.heading}</h1><p>{space.description}</p></div>
        </header>
        {connection === "offline" && <div className="alert" role="status">The local workbench service is unavailable.
          <button className="text-button" onClick={() => setRefresh((v) => v + 1)}>Retry connection</button>
        </div>}
        {error && <div className="alert" role="alert"><span>{error}</span><button type="button" className="icon-button" aria-label="Dismiss error" onClick={() => setError("")}><X size={15} /></button></div>}
        <div className="work-grid">
          <form className="card setup" onSubmit={launch}>
            <div className="card-header"><h2>Run setup</h2></div>
            <div className="form-body">
              <section className="form-section">
                <h3>Input</h3>
                {ops.length > 1 && <label className="field">Operation
                  <select aria-label="Operation" value={operation} onChange={(event) => { if ((operation === "sheaf") !== (event.target.value === "sheaf")) setUploads({}); setOperation(event.target.value); setActive(null); setTab("results"); setBackend(event.target.value === "verify" ? "gpu" : "auto"); }}>
                    {ops.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                  </select>
                </label>}
                {showInputs && <div className="segmented" aria-label="Input source">
                  <button type="button" aria-pressed={source === "example"} onClick={() => { setSource("example"); if (tab === "preview") setTab("results"); }}>Example</button>
                  <button type="button" aria-pressed={source === "upload"} onClick={() => setSource("upload")}>Upload</button>
                </div>}
                {source === "example" || !showInputs
                  ? <div className="sample-file"><FolderOpen size={18} aria-hidden="true" /><span>{sourceLabel}</span></div>
                  : space.files.map((item) => <InputFile key={item.key} label={sheafInput ? "Process graph JSON" : item.label} accept={sheafInput ? ".json" : item.accept} upload={uploads[item.key]} uploading={reading === item.key}
                      onSelect={(file) => void upload(item.key, file)}
                      onClear={() => setUploads(({ [item.key]: _removed, ...rest }) => rest)} />)}
              </section>

              <section className="form-section">
                <h3>Compute</h3>
                <div className="segmented backend-switch" aria-label="Compute backend">
                  {(["auto", "cpu", "gpu"] as const).map((value) =>
                    <button type="button" key={value} aria-pressed={value === backend} onClick={() => setBackend(value)}
                      disabled={(value === "gpu" && !allowGpu) || (value === "cpu" && operation === "verify")}>{backendTitle[value]}</button>)}
                </div>
                {requestedGpu && !gpuAvailable && <p className="form-hint warn">No CUDA device was detected. A required GPU run can fail.</p>}
                {gpuAvailable && backend !== "cpu" && allowGpu &&
                  <label className="field">GPU device<select aria-label="GPU device" value={device} onChange={(event) => setDevice(Number(event.target.value))}>
                    {devices.filter((item) => item.available).map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
                  </select></label>}
                {backend === "auto" && <p className="form-hint">Uses the supported backend for this operation. The result records which one ran.</p>}
              </section>

              {fields.length > 0 && <section className="form-section parameters">
                <button className="disclosure text-button" type="button" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}>
                  <span>Method settings</span>{advanced ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                </button>
                {advanced && fields.map((field) => field.type === "checkbox"
                  ? <label className="checkbox" key={field.name}>
                      <input type="checkbox" checked={Boolean(config[field.name])} onChange={(event) => updateParam(field.name, event.target.checked)} />{field.label}
                    </label>
                  : <label className="field" key={field.name}>{field.label}
                      {field.type === "select" ? <select value={String(config[field.name] ?? "")} onChange={(event) => updateParam(field.name, field.name === "coupling_tier" ? Number(event.target.value) : event.target.value)}>
                        {field.options?.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                      </select> : <input type="number" min={field.min} max={field.max} step={field.step} required value={String(config[field.name] ?? "")}
                        onChange={(event) => updateParam(field.name, event.target.value === "" ? "" : Number(event.target.value))} />}
                    </label>
                )}
              </section>}
              {space.id === "layered" && <p className="form-hint warn" style={{padding: "0 20px 16px"}}>
                Change detection, variance networks, and scale alignment are exploratory.
                {" "}<a href="/api/validation" target="_blank" rel="noreferrer">View validation results</a>
              </p>}
            </div>
            <div className="form-footer">
              <button className="primary" type="submit" disabled={connection !== "online" || busy || !!reading || activeIsRunning}>
                {busy ? <LoaderCircle className="spin" size={17} /> : <Play size={17} />}
                {busy ? "Starting…" : operation === "verify" ? "Verify close pass" : "Run analysis"}
                <ArrowRight size={16} className="run-arrow" aria-hidden="true" />
              </button>
            </div>
          </form>

          <section className="card output" aria-label="Run output">
            <div className="tabs" role="tablist" aria-label="Output views" onKeyDown={(event) => {
              const tabs: Tab[] = ["results", "preview", "evidence"];
              const index = tabs.indexOf(tab);
              const next = event.key === "ArrowLeft" ? (index + 2) % 3
                : event.key === "ArrowRight" ? (index + 1) % 3
                : event.key === "Home" ? 0 : event.key === "End" ? 2 : null;
              if (next === null) return;
              event.preventDefault();
              setTab(tabs[next]);
              document.getElementById("tab-" + tabs[next])?.focus();
            }}>
              {([["results", "Results"], ["preview", "Input preview"], ["evidence", "Evidence"]] as const).map(([id, label]) =>
                <button type="button" id={"tab-" + id} role="tab" aria-controls="output-panel" tabIndex={tab === id ? 0 : -1} key={id} aria-selected={tab === id} onClick={() => setTab(id)}>{label}</button>
              )}
              <span className="tab-end">
                {active && <span className={"status " + active.status}><JobMark job={active} />{statuses[active.status]}</span>}
              </span>
            </div>
            <div id="output-panel" role="tabpanel" aria-labelledby={"tab-" + tab} className="output-panel">
              {tab === "preview" && <Preview uploads={uploads} source={source} sourceLabel={sourceLabel} uploadEnabled={showInputs}
                chooseUpload={() => setSource("upload")} info={<InputSummary uploads={uploads} />} />}
              {tab !== "preview" && active &&
                <JobResults job={active} tab={tab} onCancel={() => void cancel()} cancelling={cancelling} />}
              {tab !== "preview" && !active && <div className="empty-state">
                <div className="empty-icon">{tab === "evidence" ? <ArrowDownToLine size={25} strokeWidth={1.5} /> : <ChartNoAxesCombined size={27} strokeWidth={1.5} />}</div>
                <h3>{tab === "results" ? "Ready for a run" : "No run selected"}</h3>
                <p>{tab === "results"
                  ? "Choose an input and run the analysis to view its results here."
                  : "Open a completed run to review its settings, input hashes, and artifacts."}</p>
                {tab === "results" && showInputs && <button type="button" className="text-button" onClick={() => setTab("preview")}>Review input <ChevronRight size={15} /></button>}
              </div>}
            </div>
          </section>
        </div>
      </div>
    </main>
  </div>;
}
