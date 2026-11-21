import { useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import type { Chart, Graph, Heatmap, Series } from "./types";
import { formatNumber } from "./types";

const colors = ["#126b61", "#b86445", "#725394", "#3d708b", "#9a761c", "#548c3b", "#a94a75", "#65726b"];
const ink = "#2d443e";
const muted = "#687770";
const line = "#e2e7dd";

type Point = { x: number; y: number };
type CanvasProps = {
  label: string;
  height?: number;
  draw: (ctx: CanvasRenderingContext2D, width: number, height: number) => void;
  onMove?: (position: Point, width: number, height: number) => void;
  onLeave?: () => void;
};

function PlotCanvas({ label, height = 288, draw, onMove, onLeave }: CanvasProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    function render() {
      if (!element) return;
      const width = element.clientWidth;
      if (!width) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 3);
      element.width = Math.round(width * ratio);
      element.height = Math.round(height * ratio);
      const context = element.getContext("2d");
      if (!context) return;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      draw(context, width, height);
    }
    const resize = new ResizeObserver(render);
    resize.observe(element);
    render();
    return () => resize.disconnect();
  }, [draw, height]);
  return <canvas ref={ref} className="plot-canvas" style={{ height }} role="img" aria-label={label}
    onPointerMove={onMove ? (event) => {
      const { left, top, width } = event.currentTarget.getBoundingClientRect();
      onMove({ x: event.clientX - left, y: event.clientY - top }, width, height);
    } : undefined} onPointerLeave={onLeave} />;
}

function extent(values: Iterable<number>, pad = 0.06): [number, number] {
  let low = Infinity;
  let high = -Infinity;
  for (const value of values) {
    if (value < low) low = value;
    if (value > high) high = value;
  }
  if (!Number.isFinite(low)) return [0, 1];
  const extra = high === low ? (Math.abs(low) || 1) * 0.05 : (high - low) * pad;
  return [low - extra, high + extra];
}

function drawGrid(ctx: CanvasRenderingContext2D, width: number, height: number,
  xTick: (f: number) => string, yTick: (f: number) => string) {
  const left = 66;
  const right = width - 18;
  const top = 15;
  const bottom = height - 32;
  ctx.font = "11px system-ui";
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    const row = bottom - f * (bottom - top);
    ctx.strokeStyle = line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, row);
    ctx.lineTo(right, row);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillStyle = muted;
    ctx.fillText(yTick(f), left - 9, row);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    ctx.fillText(xTick(f), left + f * (right - left), bottom + 10, (right - left) / 4 - 5);
  }
  return { left, right, top, bottom };
}

function seriesColor(series: Series, index: number) {
  return series.color || colors[index % colors.length];
}

function usePlayback(length: number) {
  const [position, setPosition] = useState(Math.max(0, length - 1));
  const [playing, setPlaying] = useState(false);
  const index = Math.min(position, Math.max(0, length - 1));
  const last = Math.max(0, length - 1);

  useEffect(() => {
    if (!playing) return;
    const step = Math.max(1, Math.ceil(length / 150));
    const interval = Math.min(230, Math.max(45, 6500 / Math.max(1, length)));
    const timer = window.setInterval(() => setPosition((current) => Math.min(last, current + step)), interval);
    return () => window.clearInterval(timer);
  }, [playing, length, last]);

  useEffect(() => {
    if (playing && index >= last) setPlaying(false);
  }, [playing, index, last]);

  function seek(next: number) {
    setPlaying(false);
    setPosition(next);
  }

  function toggle() {
    if (playing) {
      setPlaying(false);
    } else {
      if (index >= last) setPosition(0);
      setPlaying(true);
    }
  }
  return { index, last, playing, seek, toggle };
}

function PlaybackControls({ playback, controlLabel, valueLabel, coordinate }: {
  playback: ReturnType<typeof usePlayback>; controlLabel: string; valueLabel: string; coordinate: string;
}) {
  if (playback.last < 1) return null;
  return <div className="playback-controls">
    <button className="secondary" type="button" onClick={playback.toggle}
      aria-label={(playback.playing ? "Pause " : "Play ") + controlLabel}>
      {playback.playing ? <Pause size={13} /> : <Play size={13} />}
      {playback.playing ? "Pause" : "Play"}
    </button>
    <input type="range" min={0} max={playback.last} step={1} value={playback.index}
      aria-label={controlLabel + " position"} aria-valuetext={valueLabel + " " + coordinate}
      onChange={(event) => playback.seek(Number(event.target.value))} />
    <output title={coordinate}>{valueLabel} <strong>{coordinate}</strong></output>
  </div>;
}

export function LineChart({ chart }: { chart: Chart }) {
  const [hover, setHover] = useState<number | null>(null);
  const n = Math.max(0, ...chart.series.map((item) => item.values.length));
  const playback = usePlayback(n);
  const values = chart.series.flatMap((s) => s.values.filter((v): v is number => v !== null));
  const [low, high] = extent(values);
  const xValues = chart.labels?.length === n && chart.labels.every((value, i, labels) =>
    typeof value === "number" && (i === 0 || value > (labels[i - 1] as number))) ? chart.labels as number[] : undefined;
  const axisMin = xValues?.[0] ?? 0;
  const axisSpan = (xValues?.at(-1) ?? n - 1) - axisMin || 1;
  const label = (index: number) => {
    const value = chart.labels?.[index] ?? index + 1;
    return typeof value === "number" ? formatNumber(value) : value;
  };
  const highlighted = hover ?? (chart.playback ? playback.index : null);
  if (!n || !values.length) return null;
  const draw = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    if (width < 110) return;
    const { left, right, top, bottom } = drawGrid(ctx, width, height,
      (f) => xValues ? formatNumber(axisMin + f * axisSpan) : label(Math.round(f * (n - 1))), (f) => formatNumber(low + f * (high - low)));
    const xs = (i: number) => left + ((xValues?.[i] ?? i) - axisMin) * (right - left) / axisSpan;
    const ys = (v: number) => bottom - (v - low) * (bottom - top) / (high - low);
    chart.series.forEach((series, index) => {
      ctx.beginPath();
      ctx.strokeStyle = seriesColor(series, index);
      ctx.lineWidth = 1.8;
      let hasPoint = false;
      for (let i = 0; i < series.values.length; i++) {
        const v = series.values[i];
        if (v === null) { hasPoint = false; continue; }
        if (hasPoint) ctx.lineTo(xs(i), ys(v));
        else ctx.moveTo(xs(i), ys(v));
        hasPoint = true;
      }
      ctx.stroke();
      if (series.values.length === 1 && series.values[0] !== null) {
        ctx.beginPath();
        ctx.arc(xs(0), ys(series.values[0]), 3, 0, 2 * Math.PI);
        ctx.fillStyle = seriesColor(series, index);
        ctx.fill();
      }
    });
    if (highlighted !== null && highlighted < n) {
      const x = xs(highlighted);
      ctx.strokeStyle = "#96a69a";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      chart.series.forEach((s, index) => {
        const v = s.values[highlighted];
        if (v == null) return;
        ctx.beginPath();
        ctx.arc(x, ys(v), 3.2, 0, 2 * Math.PI);
        ctx.fillStyle = seriesColor(s, index);
        ctx.fill();
      });
    }
  };
  return <figure className="figure">
    <div className="figure-heading">
      <h3>{chart.title}</h3>
      <span>{chart.yLabel}</span>
    </div>
    <PlotCanvas label={chart.title + ", " + chart.yLabel + " by " + chart.xLabel} draw={draw}
      onMove={({ x }, width) => {
        const point = Math.max(0, Math.min(1, (x - 66) / Math.max(1, width - 84)));
        if (!xValues) { setHover(Math.round(point * (n - 1))); return; }
        const target = axisMin + point * axisSpan;
        let first = 0, last = n - 1;
        while (first < last) {
          const middle = Math.floor((first + last) / 2);
          if (xValues[middle] < target) first = middle + 1; else last = middle;
        }
        setHover(first > 0 && target - xValues[first - 1] < xValues[first] - target ? first - 1 : first);
      }}
      onLeave={() => setHover(null)} />
    <figcaption>
      <span className="axis-label">{chart.xLabel}</span>
      <div className="legend">{chart.series.map((s, index) =>
        <span key={index}><span className="swatch" style={{ backgroundColor: seriesColor(s, index) }} />
          {s.name}{highlighted !== null ? " · " + formatNumber(s.values[highlighted]) : ""}</span>
      )}</div>
    </figcaption>
    {chart.playback && <PlaybackControls playback={playback} controlLabel="relation timeline"
      valueLabel="Window center" coordinate={label(playback.index)} />}
  </figure>;
}

export function HeatmapChart({ heatmap }: { heatmap: Heatmap }) {
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);
  const nRows = heatmap.values.length;
  const nCols = Math.max(0, ...heatmap.values.map((r) => r.length));
  const dense = heatmap.values.flatMap((row) => row.filter((value): value is number => value !== null));
  const [lo, hi] = extent(dense, 0);
  if (!nCols || !nRows || !dense.length) return null;
  const height = Math.max(175, Math.min(345, nRows * 23 + 35));
  const left = 78;
  const top = 10;
  const draw = (ctx: CanvasRenderingContext2D, width: number) => {
    if (width <= left + 15) return;
    const rowHeight = (height - top - 25) / nRows;
    const colWidth = (width - left - 14) / nCols;
    const maxAbs = Math.max(Math.abs(lo), Math.abs(hi), Number.EPSILON);
    heatmap.values.forEach((row, i) => {
      if (nRows <= 24 || i % Math.ceil(nRows / 16) === 0) {
        ctx.font = "11px system-ui";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillStyle = muted;
        ctx.fillText(heatmap.rows?.[i] || String(i + 1), left - 7, top + (i + 0.5) * rowHeight, left - 12);
      }
      row.forEach((v, j) => {
        const intensity = v == null ? 0 : Math.min(1, Math.abs(v) / maxAbs);
        ctx.fillStyle = v == null ? "#edf0e7" : v < 0
          ? "rgba(177,83,51," + (0.10 + 0.88 * intensity) + ")"
          : "rgba(18,107,97," + (0.10 + 0.88 * intensity) + ")";
        ctx.fillRect(left + j * colWidth, top + i * rowHeight, Math.max(1, colWidth - 0.65), Math.max(1, rowHeight - 0.65));
      });
    });
    if (hover) {
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(left + hover.col * colWidth, top + hover.row * rowHeight, Math.max(1, colWidth), Math.max(1, rowHeight));
    }
  };
  const cell = hover ? heatmap.values[hover.row]?.[hover.col] : null;
  return <figure className="figure">
    <div className="figure-heading"><h3>{heatmap.title}</h3><span>{nRows} × {nCols}</span></div>
    <PlotCanvas label={heatmap.title + " heatmap showing " + nRows + " rows by " + nCols + " columns"} height={height} draw={draw}
      onMove={({ x, y }, width) => {
        const col = Math.floor((x - left) / (width - left - 14) * nCols);
        const row = Math.floor((y - top) / (height - top - 25) * nRows);
        setHover(col < 0 || row < 0 || col >= nCols || row >= nRows ? null : { row, col });
      }} onLeave={() => setHover(null)} />
    <figcaption><div className="legend">
      <span className="swatch warm" /> {formatNumber(lo)}
      <span className="heat-scale" />
      {formatNumber(hi)} <span className="swatch cool" />
      {hover && <span className="heat-cell">{heatmap.rows?.[hover.row] || hover.row + 1} / {heatmap.columns?.[hover.col] || hover.col + 1} · {formatNumber(cell)}</span>}
    </div></figcaption>
  </figure>;
}

export function NetworkGraph({ graph }: { graph: Graph }) {
  const [selected, setSelected] = useState("");
  const nodes = graph.nodes.slice(0, 64);
  if (!nodes.length) return null;
  const neighborCount = graph.edges.filter((edge) => edge.source === selected || edge.target === selected).length;
  const draw = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    const cx = width / 2;
    const cy = height / 2;
    const rad = Math.min(width / 2 - 34, height / 2 - 26);
    if (rad <= 0) return;
    const coordinates = new Map(nodes.map((node, index) => {
      const angle = 2 * Math.PI * index / nodes.length - Math.PI / 2;
      return [node.id, { x: cx + rad * Math.cos(angle), y: cy + rad * Math.sin(angle) }] as const;
    }));
    graph.edges.forEach((edge) => {
      const a = coordinates.get(edge.source);
      const b = coordinates.get(edge.target);
      if (!a || !b) return;
      const highlight = selected === edge.source || selected === edge.target;
      ctx.strokeStyle = highlight ? (edge.weight != null && edge.weight < 0 ? "#b86445" : colors[0]) : "#9caea175";
      ctx.beginPath();
      ctx.lineWidth = highlight ? 1.9 : 0.75;
      if (edge.source === edge.target) {
        const length = Math.hypot(cx - a.x, cy - a.y) || 1;
        ctx.arc(a.x + (cx - a.x) * 12 / length, a.y + (cy - a.y) * 12 / length, 12, 0, Math.PI * 2);
      } else {
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
      ctx.stroke();
    });
    nodes.forEach((node) => {
      const p = coordinates.get(node.id)!;
      ctx.fillStyle = node.id === selected ? colors[1] : colors[0];
      ctx.beginPath();
      ctx.arc(p.x, p.y, node.id === selected ? 6.5 : Math.max(3, 7 - nodes.length / 10), 0, 2 * Math.PI);
      ctx.fill();
      if (nodes.length <= 16 || node.id === selected) {
        ctx.font = "11px system-ui";
        ctx.fillStyle = ink;
        ctx.textAlign = p.x > cx ? "left" : "right";
        ctx.textBaseline = p.y > cy ? "top" : "bottom";
        ctx.fillText(node.label, p.x + (p.x > cx ? 9 : -9), p.y + (p.y > cy ? 9 : -9), 100);
      }
    });
  };
  return <figure className="figure">
    <div className="figure-heading"><h3>Relationship network</h3><span>{graph.nodes.length} {graph.mode === "relations" ? "spans" : "nodes"} · {graph.edges.length} {graph.mode === "relations" ? "relation blocks" : "edges"}</span></div>
    <PlotCanvas label={"Network diagram with " + nodes.length + " displayed nodes"} draw={draw} />
    <figcaption><label className="graph-focus">Focus a node <select value={selected} onChange={(event) => setSelected(event.target.value)}>
      <option value="">All nodes</option>
      {nodes.map((node) => <option key={node.id} value={node.id}>{node.label}</option>)}
    </select></label>
      {selected && <span>{neighborCount} relationships</span>}
      {nodes.length < graph.nodes.length && <span>Showing {nodes.length} of {graph.nodes.length} nodes</span>}
    </figcaption>
  </figure>;
}

export type Trajectory = Array<Array<Point | null>>;

export function TrajectoryChart({ trajectory, times }: { trajectory: Trajectory; times: Array<number | null> }) {
  const playback = usePlayback(times.length);
  const time = times[playback.index];
  const points = trajectory.flatMap((body) => body.filter((p): p is Point => p !== null));
  if (!points.length) return null;
  const [x0, x1] = extent(points.map((p) => p.x), 0.12);
  const [y0, y1] = extent(points.map((p) => p.y), 0.12);
  const draw = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    if (width < 110) return;
    const gridWidth = width - 84;
    const gridHeight = height - 47;
    const units = Math.max((x1 - x0) / gridWidth, (y1 - y0) / gridHeight);
    const spanX = gridWidth * units;
    const spanY = gridHeight * units;
    const leftX = (x0 + x1 - spanX) / 2;
    const bottomY = (y0 + y1 - spanY) / 2;
    const { left, bottom } = drawGrid(ctx, width, height,
      (f) => formatNumber(leftX + f * spanX), (f) => formatNumber(bottomY + f * spanY));
    for (const [index, body] of trajectory.entries()) {
      ctx.beginPath();
      ctx.strokeStyle = colors[index % colors.length];
      ctx.lineWidth = 1.5;
      let keep = false;
      const retained = body.slice(0, playback.index + 1);
      for (const point of retained) {
        if (!point) { keep = false; continue; }
        const x = left + (point.x - leftX) / units;
        const y = bottom - (point.y - bottomY) / units;
        if (keep) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
        keep = true;
      }
      ctx.stroke();
      const end = retained.findLast((p) => p !== null);
      if (end) {
        ctx.beginPath();
        ctx.arc(left + (end.x - leftX) / units, bottom - (end.y - bottomY) / units, 3.8, 0, 2 * Math.PI);
        ctx.fillStyle = colors[index % colors.length];
        ctx.fill();
      }
    }
  };
  return <figure className="figure">
    <div className="figure-heading"><h3>Cartesian trajectory</h3><span>XY projection</span></div>
    <PlotCanvas label="Cartesian trajectory on the XY plane with one path per body" height={320} draw={draw} />
    <figcaption><div className="legend">{trajectory.map((_, i) =>
      <span key={i}><span className="swatch" style={{ backgroundColor: colors[i % colors.length] }} />Body {i + 1}</span>
    )}</div></figcaption>
    <PlaybackControls playback={playback} controlLabel="trajectory" valueLabel={time == null ? "Checkpoint" : "Physical time"}
      coordinate={time == null ? String(playback.index + 1) : formatNumber(time)} />
  </figure>;
}

export function OutcomeChart({ points }: { points: Array<Point & { label: string }> }) {
  const classes = [...new Set(points.map((point) => point.label))].sort();
  const [x0, x1] = extent(points.map((p) => p.x), 0.14);
  const [y0, y1] = extent(points.map((p) => p.y), 0.14);
  const draw = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    if (width < 110) return;
    const grid = drawGrid(ctx, width, height, (f) => formatNumber(x0 + f * (x1 - x0)), (f) => formatNumber(y0 + f * (y1 - y0)));
    for (const point of points) {
      const x = grid.left + (point.x - x0) * (grid.right - grid.left) / (x1 - x0);
      const y = grid.bottom - (point.y - y0) * (grid.bottom - grid.top) / (y1 - y0);
      ctx.fillStyle = colors[classes.indexOf(point.label) % colors.length];
      ctx.beginPath();
      ctx.arc(x, y, points.length < 40 ? 5 : points.length < 500 ? 2.8 : 1.5, 0, 2 * Math.PI);
      ctx.fill();
    }
  };
  return <figure className="figure">
    <div className="figure-heading"><h3>Planar outcome by initial condition</h3><span>{points.length} points</span></div>
    <PlotCanvas label="Planar outcome labels for the initial X and Y coordinates" draw={draw} />
    <figcaption><span className="axis-label">Initial X · Initial Y</span><div className="legend">{classes.map((id, i) =>
      <span key={id}><span className="swatch" style={{ backgroundColor: colors[i % colors.length] }} />Label {id}</span>
    )}</div></figcaption>
  </figure>;
}
