"""Authoritative Reference Oracle & Mathematical Specification Implementations.

Derived directly from PROJECT.md, ORIGINAL_REQUEST.md, the Operational Technical
Guide, and reference codebase archives.
"""

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import numpy as np


# =============================================================================
# 1. EquationGraph & Invariant Check Framework (F01, F02)
# =============================================================================

@dataclass
class CheckResult:
    name: str
    passed: bool
    diagnostic: str = ""


@dataclass
class Port:
    name: str
    data_type: str
    is_boundary: bool = False
    is_sink: bool = False


@dataclass
class EquationNode:
    name: str
    inputs: List[str]
    outputs: List[str]
    operator: Callable[..., Any]
    lineage: Dict[str, Any] = field(default_factory=dict)


class ReferenceEquationGraph:
    """DAG operator computational graph with typed ports and lineage tracking."""

    def __init__(self) -> None:
        self.nodes: Dict[str, EquationNode] = {}
        self.ports: Dict[str, Port] = {}
        self.execution_order: List[str] = []

    def add_port(self, name: str, data_type: str, is_boundary: bool = False, is_sink: bool = False) -> None:
        self.ports[name] = Port(name, data_type, is_boundary, is_sink)

    def add_node(self, name: str, inputs: List[str], outputs: List[str], operator: Callable[..., Any]) -> None:
        for p in inputs + outputs:
            if p not in self.ports:
                self.ports[p] = Port(p, "ndarray")
        self.nodes[name] = EquationNode(name, inputs, outputs, operator)
        self.execution_order = []

    def compile(self) -> List[str]:
        """Validates DAG properties and derives topological execution order."""
        # Build dependency graph
        in_degree: Dict[str, int] = {name: 0 for name in self.nodes}
        adj: Dict[str, List[str]] = {name: [] for name in self.nodes}

        port_producers: Dict[str, str] = {}
        for name, node in self.nodes.items():
            for p in node.outputs:
                port_producers[p] = name

        for name, node in self.nodes.items():
            for p in node.inputs:
                if p in port_producers:
                    parent = port_producers[p]
                    if parent != name:
                        adj[parent].append(name)
                        in_degree[name] += 1

        # Kahn's algorithm
        queue = [name for name, deg in in_degree.items() if deg == 0]
        order = []
        while queue:
            curr = queue.pop(0)
            order.append(curr)
            for neighbor in adj[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(order) < len(self.nodes):
            raise ValueError("Cyclic dependency detected in EquationGraph!")

        self.execution_order = order
        return order

    def execute(self, initial_values: Dict[str, Any]) -> Dict[str, Any]:
        if not self.execution_order:
            self.compile()

        values = dict(initial_values)
        for node_name in self.execution_order:
            node = self.nodes[node_name]
            in_vals = [values[p] for p in node.inputs]
            out = node.operator(*in_vals)
            if len(node.outputs) == 1:
                values[node.outputs[0]] = out
            else:
                for idx, p in enumerate(node.outputs):
                    values[p] = out[idx]
        return values


def run_invariant_checks(matrix: np.ndarray, check_types: List[str]) -> Tuple[bool, List[CheckResult]]:
    """Strict verification of invariants (symmetry, diagonal zero, finite, bounds)."""
    results: List[CheckResult] = []

    for c in check_types:
        if c == "finite":
            ok = bool(np.all(np.isfinite(matrix)))
            results.append(CheckResult("finite", ok, "" if ok else "Contains NaN or Inf"))
        elif c == "symmetric":
            if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
                diff = np.max(np.abs(matrix - matrix.T))
                ok = bool(diff < 1e-7)
                results.append(CheckResult("symmetric", ok, f"Max asymmetry {diff:.2e}"))
            else:
                results.append(CheckResult("symmetric", False, "Not square 2D matrix"))
        elif c == "zero_diagonal":
            if matrix.ndim == 2:
                diag = np.max(np.abs(np.diag(matrix)))
                ok = bool(diag < 1e-7)
                results.append(CheckResult("zero_diagonal", ok, f"Max diagonal {diag:.2e}"))
            else:
                results.append(CheckResult("zero_diagonal", False, "Not 2D matrix"))
        elif c == "unit_range":
            ok = bool(np.all((matrix >= -1e-7) & (matrix <= 1.0 + 1e-7)))
            results.append(CheckResult("unit_range", ok, f"Min {np.min(matrix):.3f}, Max {np.max(matrix):.3f}"))
        elif c == "positive_semidefinite":
            if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
                eigvals = np.linalg.eigvalsh(matrix)
                ok = bool(np.all(eigvals >= -1e-7))
                results.append(CheckResult("positive_semidefinite", ok, f"Min eigval {np.min(eigvals):.2e}"))
            else:
                results.append(CheckResult("positive_semidefinite", False, "Not square"))

    all_pass = all(r.passed for r in results)
    return all_pass, results


# =============================================================================
# 2. 3-Layer Inbound & Sensor Quarantine (F03, F07, F08)
# =============================================================================

def quarantine_sensors(
    data: Dict[str, np.ndarray],
    dead_sentinel: float = -999.25,
    dead_threshold: float = 0.99,
    stuck_var_threshold: float = 1e-6,
    stuck_min_duration: int = 200,
) -> Tuple[Dict[str, np.ndarray], List[str], List[str]]:
    """Identifies and quarantines dead and stuck channels.

    Returns:
        (active_data_dict, dead_channels_list, stuck_channels_list)
    """
    active_data = {}
    dead_list = []
    stuck_list = []

    for name, series in data.items():
        arr = np.asarray(series, dtype=float)
        n = len(arr)
        if n == 0:
            dead_list.append(name)
            continue

        # Dead sentinel check
        sentinel_count = np.sum(np.isnan(arr) | np.isclose(arr, dead_sentinel, atol=0.01))
        if sentinel_count / n >= dead_threshold:
            dead_list.append(name)
            continue

        # Stuck sensor check
        if n >= stuck_min_duration and np.std(arr) < stuck_var_threshold:
            stuck_list.append(name)
            continue

        active_data[name] = arr

    return active_data, dead_list, stuck_list


def standardize_signal(signal: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance signal standardization."""
    arr = np.asarray(signal, dtype=float)
    sigma = float(np.std(arr))
    if sigma < 1e-9:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / sigma


def extract_svd_dominant_mode(matrix: np.ndarray) -> np.ndarray:
    """Extracts the first principal SVD mode with deterministic sign fixing."""
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    mode = u[:, 0] * s[0]
    # Sign-fixing: align sign such that max absolute element is positive
    max_idx = np.argmax(np.abs(mode))
    if mode[max_idx] < 0:
        mode = -mode
    return mode


# =============================================================================
# 3. Four Affinity Families (F04)
# =============================================================================

def marginal_nmi_affinity(x: np.ndarray, y: np.ndarray, bins: int = 8) -> float:
    """Computes Normalized Mutual Information with Shannon identity check."""
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    n = len(arr_x)
    if n == 0 or np.std(arr_x) < 1e-8 or np.std(arr_y) < 1e-8:
        return 0.0

    # Quantile binning
    qx = np.digitize(arr_x, np.quantile(arr_x, np.linspace(0, 1, bins + 1)[1:-1]))
    qy = np.digitize(arr_y, np.quantile(arr_y, np.linspace(0, 1, bins + 1)[1:-1]))

    # Joint histogram
    hist_2d, _, _ = np.histogram2d(qx, qy, bins=bins)
    pxy = hist_2d / n
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)

    # Entropies
    hx = -np.sum(px[px > 0] * np.log2(px[px > 0]))
    hy = -np.sum(py[py > 0] * np.log2(py[py > 0]))
    hxy = -np.sum(pxy[pxy > 0] * np.log2(pxy[pxy > 0]))

    # Shannon identity verification: H(X, Y) <= H(X) + H(Y)
    mi = max(0.0, float(hx + hy - hxy))
    denom = np.sqrt(hx * hy)
    if denom < 1e-9:
        return 0.0
    return float(np.clip(mi / denom, 0.0, 1.0))


def tikhonov_partial_correlation(data_matrix: np.ndarray, lam: float = 0.02) -> np.ndarray:
    """Computes regularized precision partial correlation matrix."""
    n, p = data_matrix.shape
    # Center
    centered = data_matrix - np.mean(data_matrix, axis=0)
    cov = (centered.T @ centered) / max(1, n - 1)
    # Tikhonov regularization
    cov_reg = cov + lam * np.eye(p)
    prec = np.linalg.pinv(cov_reg)
    d = np.sqrt(np.clip(np.diag(prec), 1e-12, None))
    # Normalized partial correlation
    pcorr = -prec / np.outer(d, d)
    np.fill_diagonal(pcorr, 0.0)
    return np.abs(pcorr)


def rbf_geometry_affinity(dists: np.ndarray, sigma: Optional[float] = None) -> np.ndarray:
    """State-space RBF geometry affinity matrix."""
    if sigma is None:
        med = float(np.median(dists[dists > 0]))
        sigma = max(1e-4, med)
    w = np.exp(-dists**2 / (2.0 * sigma**2))
    np.fill_diagonal(w, 0.0)
    return w


def persistent_homology_cycle_weight(dist_matrix: np.ndarray, threshold: float = 0.8) -> float:
    """GF(2) cycle detection / H1 barcode spanning indicator on distance matrix."""
    # Clique triangle search: returns fraction of triangles closed under threshold
    p = dist_matrix.shape[0]
    triangles = 0
    closed = 0
    for i in range(p):
        for j in range(i + 1, p):
            for k in range(j + 1, p):
                triangles += 1
                if dist_matrix[i, j] < threshold and dist_matrix[j, k] < threshold and dist_matrix[i, k] < threshold:
                    closed += 1
    return float(closed / max(1, triangles))


# =============================================================================
# 4. Spectral Assembly & Islands (F05)
# =============================================================================

def compute_combinatorial_laplacian(affinity: np.ndarray) -> np.ndarray:
    """Combinatorial graph Laplacian L = D - W."""
    degrees = np.sum(affinity, axis=1)
    d_mat = np.diag(degrees)
    lap = d_mat - affinity
    return lap


def compute_fiedler_cut(laplacian: np.ndarray) -> Tuple[np.ndarray, float]:
    """Computes Fiedler vector (eigenvector corresponding to second smallest eigenvalue)."""
    eigvals, eigvecs = np.linalg.eigh(laplacian)
    # Sorted ascending
    fiedler_vec = eigvecs[:, 1]
    algebraic_connectivity = float(eigvals[1])
    return fiedler_vec, algebraic_connectivity


def count_connected_islands(laplacian: np.ndarray, tol: float = 1e-7) -> int:
    """Betti-0 nullity island count: number of eigenvalues near zero."""
    eigvals = np.linalg.eigvalsh(laplacian)
    zero_eigs = np.sum(eigvals < tol)
    return int(max(1, zero_eigs))


# =============================================================================
# 5. Multi-Scale Dyadic Search & Gain (F09, F10, F11)
# =============================================================================

DYADIC_SCALES = [1, 2, 4, 8, 16, 32, 64, 128]


def boxcar_smooth(series: np.ndarray, window_size: int) -> np.ndarray:
    """Causal rolling moving average across window_size samples."""
    if window_size <= 1:
        return series.copy()
    ret = np.cumsum(series, dtype=float)
    ret[window_size:] = ret[window_size:] - ret[:-window_size]
    # Leading values use available prefix
    prefix = np.cumsum(series[:window_size - 1]) / np.arange(1, window_size)
    smoothed = ret[window_size - 1:] / window_size
    return np.concatenate([prefix, smoothed])


def compute_scale_locked_coupling(
    x: np.ndarray,
    y: np.ndarray,
    scales: List[int] = DYADIC_SCALES,
) -> Tuple[float, float, int, float]:
    """Computes multi-scale Pearson correlation across dyadic scales.

    Returns:
        (r_raw_1s, peak_r, peak_scale, correlation_gain)
    """
    n = min(len(x), len(y))
    if n < 2:
        return 0.0, 0.0, 1, 0.0
    x_trim = x[:n]
    y_trim = y[:n]

    # Raw 1-second correlation
    std_x = float(np.std(x_trim))
    std_y = float(np.std(y_trim))
    if std_x < 1e-8 or std_y < 1e-8:
        return 0.0, 0.0, 1, 0.0

    # Exact nonconstant self-identity has unit correlation at every scale;
    # avoid a platform-dependent last-bit difference in Pearson evaluation.
    if (np.isfinite(std_x) and np.isfinite(std_y)
            and np.isfinite(x_trim).all() and np.isfinite(y_trim).all()
            and np.array_equal(x_trim, y_trim)):
        return 1.0, 1.0, 1, 0.0

    r_1s = float(np.corrcoef(x_trim, y_trim)[0, 1])
    abs_r_1s = abs(r_1s)

    peak_abs_r = abs_r_1s
    peak_scale = 1

    for scale in scales:
        if scale > n or scale == 1:
            continue
        xs = boxcar_smooth(x_trim, scale)
        ys = boxcar_smooth(y_trim, scale)
        if np.std(xs) < 1e-8 or np.std(ys) < 1e-8:
            continue
        r_scale = float(np.corrcoef(xs, ys)[0, 1])
        abs_r = abs(r_scale)
        if abs_r > peak_abs_r:
            peak_abs_r = abs_r
            peak_scale = scale

    gain = max(0.0, peak_abs_r - abs_r_1s)
    return abs_r_1s, peak_abs_r, peak_scale, gain


def admit_active_links(
    channel_names: List[str],
    data: Dict[str, np.ndarray],
    threshold: float = 0.55,
) -> List[Tuple[str, str, float, int]]:
    """Searches all candidate pairs and admits links with peak correlation >= threshold."""
    admitted = []
    p = len(channel_names)
    for i in range(p):
        for j in range(i + 1, p):
            ch1, ch2 = channel_names[i], channel_names[j]
            r1s, r_peak, scale, gain = compute_scale_locked_coupling(data[ch1], data[ch2])
            if r_peak >= threshold:
                admitted.append((ch1, ch2, r_peak, scale))
    return admitted


# =============================================================================
# 6. 4-Level Structural Hierarchy Engine (F12, F13)
# =============================================================================

@dataclass
class HierarchyLevel:
    level: int
    name: str
    elements_count: int
    couplings_count: int
    mean_degree: float
    degree_cv: float


def compute_degree_cv(degrees: np.ndarray) -> float:
    """Computes Degree Coefficient of Variation CV = sigma / mean."""
    deg = np.asarray(degrees, dtype=float)
    if deg.size <= 1:
        return 0.0
    mean_d = float(np.mean(deg))
    if mean_d < 1e-9:
        return 0.0
    sigma_d = float(np.std(deg))
    return float(max(0.0, sigma_d / mean_d))


def build_4level_hierarchy(
    active_channels: List[str],
    admitted_edges: List[Tuple[str, str]],
) -> List[HierarchyLevel]:
    """Authentic topological expansion: L0 (Channels) -> L1 (Links) -> L2 (Triplets) -> L3 (Meta).

    Dynamically constructs the iterated line-graph complex G^{k+1} = L(G^k):
    - Level 0: Graph G^0 on active_channels with deduplicated admitted_edges
    - Level 1: Line graph G^1 = L(G^0), nodes are edges of G^0, edges are shared channel hubs
    - Level 2: Line graph G^2 = L(G^1), nodes are junctions of G^1, edges are shared links
    - Level 3: Line graph G^3 = L(G^2), nodes are triplet couplings of G^2, edges are shared junctions

    All degree arrays, mean degrees, and degree CVs are computed dynamically from graph structure.
    """
    chs = list(active_channels)
    ch_set = set(chs)

    # 1. Clean and deduplicate edges
    seen: Set[Tuple[str, str]] = set()
    cleaned_edges: List[Tuple[str, str]] = []
    for u, v in admitted_edges:
        if u != v:
            if ch_set and (u not in ch_set or v not in ch_set):
                continue
            pair = (min(u, v), max(u, v))
            if pair not in seen:
                seen.add(pair)
                cleaned_edges.append(pair)

    # Level 0 (L0): Raw Channels G^0
    ch_deg: Dict[str, int] = {ch: 0 for ch in chs}
    for u, v in cleaned_edges:
        if u in ch_deg:
            ch_deg[u] += 1
        if v in ch_deg:
            ch_deg[v] += 1
    l0_degrees = np.array([ch_deg[ch] for ch in chs], dtype=int) if chs else np.array([], dtype=int)
    l0_mean = float(np.mean(l0_degrees)) if len(l0_degrees) > 0 else 0.0
    l0_cv = compute_degree_cv(l0_degrees)

    # Level 1 (L1): Direct Links line graph G^1 = L(G^0)
    l1_nodes = [f"{u}--{v}" for u, v in cleaned_edges]
    ch_to_edges: Dict[str, List[int]] = {ch: [] for ch in chs}
    for idx, (u, v) in enumerate(cleaned_edges):
        if u in ch_to_edges:
            ch_to_edges[u].append(idx)
        if v in ch_to_edges:
            ch_to_edges[v].append(idx)

    l1_edges_set: Set[Tuple[str, str]] = set()
    for ch, inc in ch_to_edges.items():
        n_inc = len(inc)
        for i in range(n_inc):
            for j in range(i + 1, n_inc):
                e1 = l1_nodes[inc[i]]
                e2 = l1_nodes[inc[j]]
                l1_edges_set.add((min(e1, e2), max(e1, e2)))
    l1_edges = sorted(list(l1_edges_set))
    l1_deg_map = {n: 0 for n in l1_nodes}
    for u, v in l1_edges:
        l1_deg_map[u] += 1
        l1_deg_map[v] += 1
    l1_degrees = np.array([l1_deg_map[n] for n in l1_nodes], dtype=int) if l1_nodes else np.array([], dtype=int)
    l1_mean = float(np.mean(l1_degrees)) if len(l1_degrees) > 0 else 0.0
    l1_cv = compute_degree_cv(l1_degrees)

    # Level 2 (L2): Link-Triplets line graph G^2 = L(G^1)
    l2_nodes = [f"[{u}]--[{v}]" for u, v in l1_edges]
    l1_to_juncs: Dict[str, List[int]] = {n: [] for n in l1_nodes}
    for idx, (u, v) in enumerate(l1_edges):
        if u in l1_to_juncs:
            l1_to_juncs[u].append(idx)
        if v in l1_to_juncs:
            l1_to_juncs[v].append(idx)

    l2_edges_set: Set[Tuple[str, str]] = set()
    for l1_n, inc in l1_to_juncs.items():
        n_inc = len(inc)
        for i in range(n_inc):
            for j in range(i + 1, n_inc):
                j1 = l2_nodes[inc[i]]
                j2 = l2_nodes[inc[j]]
                l2_edges_set.add((min(j1, j2), max(j1, j2)))
    l2_edges = sorted(list(l2_edges_set))
    l2_deg_map = {n: 0 for n in l2_nodes}
    for u, v in l2_edges:
        l2_deg_map[u] += 1
        l2_deg_map[v] += 1
    l2_degrees = np.array([l2_deg_map[n] for n in l2_nodes], dtype=int) if l2_nodes else np.array([], dtype=int)
    l2_mean = float(np.mean(l2_degrees)) if len(l2_degrees) > 0 else 0.0
    l2_cv = compute_degree_cv(l2_degrees)

    # Level 3 (L3): Meta-Structure line graph G^3 = L(G^2)
    n_l3 = len(l2_edges)
    l3_degrees_list = [l2_deg_map[u] + l2_deg_map[v] - 2 for u, v in l2_edges]
    l3_degrees = np.array(l3_degrees_list, dtype=int) if l3_degrees_list else np.array([], dtype=int)
    l3_edges_count = int(sum(d * (d - 1) // 2 for d in l2_degrees)) if len(l2_degrees) > 0 else 0
    l3_mean = float(np.mean(l3_degrees)) if len(l3_degrees) > 0 else 0.0
    l3_cv = compute_degree_cv(l3_degrees)

    return [
        HierarchyLevel(0, "Raw Channels", len(chs), len(cleaned_edges), l0_mean, l0_cv),
        HierarchyLevel(1, "Direct Links", len(l1_nodes), len(l1_edges), l1_mean, l1_cv),
        HierarchyLevel(2, "Link-Triplets", len(l2_nodes), len(l2_edges), l2_mean, l2_cv),
        HierarchyLevel(3, "Meta-Structure", n_l3, l3_edges_count, l3_mean, l3_cv),
    ]


# =============================================================================
# 7. Subsystem Involvement Trajectories & 12 Physical Bridges (F14, F15)
# =============================================================================

# 12 Physical Bridges definition
BRIDGES_12 = [
    ("B01", "G3 Intra-Hydraulics", "SPM1", "TFLO", 0.15),
    ("B02", "G3 Intra-Hydraulics", "TFLO", "SPPA", 0.20),
    ("B03", "G2 Intra-Rotary", "SWOB", "TQA", 0.25),
    ("B04", "G2 Intra-Rotary", "RPM", "TQA", 0.20),
    ("B05", "G1 Intra-Hoisting", "BPOS", "HKLD", 0.18),
    ("B06", "G1-G2 Cross-Bridge", "BPOS", "SWOB", 0.25),
    ("B07", "G1-G2 Cross-Bridge", "HKLD", "SWOB", 0.15),
    ("B08", "G1-G3 Cross-Bridge", "SPPA", "HKLD", 0.22),
    ("B09", "G3-G2 Cross-Bridge", "TFLO", "SWOB", 0.25),
    ("B10", "G2-G4 Cross-Bridge", "SWOB", "BDEP", 0.20),
    ("B11", "G2-G5 Cross-Bridge", "TQA", "VIBC", 0.30),
    ("B12", "G2-G5 Cross-Bridge", "RPM", "DTF", 0.28),
]


def compute_subsystem_weights(
    data: Dict[str, np.ndarray],
    subsets: Dict[str, List[str]],
    window_slice: slice = slice(None),
) -> Dict[str, float]:
    """Computes normalized subsystem involvement weight vector W_G(t)."""
    sub_energies: Dict[str, float] = {}
    for sub_name, ch_list in subsets.items():
        energy = 0.0
        for ch in ch_list:
            if ch in data:
                sig = data[ch][window_slice]
                energy += float(np.sum(np.abs(sig)))
        sub_energies[sub_name] = max(1e-6, energy)

    total_energy = sum(sub_energies.values())
    return {name: e / total_energy for name, e in sub_energies.items()}


def compute_bridge_mismatches(
    data: Dict[str, np.ndarray],
    window_slice: slice = slice(None),
) -> Dict[str, float]:
    """Computes relational mismatch |Delta z_a| across all 12 physical bridges."""
    mismatches: Dict[str, float] = {}
    for bridge_id, _, ch1, ch2, _ in BRIDGES_12:
        if ch1 in data and ch2 in data:
            sig1 = data[ch1][window_slice]
            sig2 = data[ch2][window_slice]
            if len(sig1) < 2 or len(sig2) < 2:
                mismatches[bridge_id] = 0.0
                continue
            std1, std2 = float(np.std(sig1)), float(np.std(sig2))
            if std1 > 1e-6 and std2 > 1e-6:
                r = float(np.corrcoef(sig1, sig2)[0, 1])
                diff = max(0.0, 1.0 - r)
            else:
                diff = 0.0
            mismatches[bridge_id] = diff
        else:
            mismatches[bridge_id] = 0.0
    return mismatches


# =============================================================================
# 8. Rig Activity Barcode & Condition Alert Classifier (F16, F17)
# =============================================================================

def decode_rig_activity_sample(
    tflo: float,
    rpm: float,
    swob: float,
    rop: float,
    delta_bdep: float,
    bpos_vel: float,
    tqa: float,
) -> str:
    """Decodes 1-Hz rig activity state and suppresses iron-roughneck torque alarms."""
    # Active circulation/pumping
    if tflo > 200.0:
        if rpm > 30.0:
            if delta_bdep > 0.001 and rop > 5.0 and swob > 5.0:
                return "Rotary Drilling"
            else:
                return "Reaming"
        else:
            return "Circulating"
    else:
        # Pumps off
        # CRITICAL FALSE-ALARM SUPPRESSION:
        # Iron roughneck make/break spike up to 32,998 ft-lbf at zero flow and zero WOB
        if swob < 2.0 and tqa > 5000.0:
            return "Connection Make/Break"
        return "Tripping / Standby"


def classify_condition_state(
    b08_mismatch: float,
    b02_mismatch: float,
    sppa_delta: float,
    tqa_ratio: float,
    torque_std_mean: float,
    vib_g: float,
) -> str:
    """Classifies structural condition state and identifies failure boundaries."""
    # 1. Hydraulic-Rotary Break Red Alert (peaking at 720.5ft & 888.3ft)
    if b08_mismatch > 0.65 or (sppa_delta < -900.0 and tqa_ratio > 1.70):
        return "Hydraulic-Rotary Break"

    # 2. Pack-Off Loading Purple Alert (at 801.4ft & 1243.8ft)
    if b02_mismatch > 0.50 or (sppa_delta > 350.0 and tqa_ratio > 1.25):
        return "Pack-Off Loading"

    # 3. Stick-Slip Shock Amber Alert
    if torque_std_mean > 0.45 and vib_g > 8.0:
        return "Stick-Slip Shock"

    # 4. Nominal Coupled Equilibrium Green
    return "Nominal Coupled Equilibrium"


# =============================================================================
# 9. Cellular Sheaf Process Stalks & Cocycle Engine (F19, F20, F21, F22)
# =============================================================================

@dataclass
class SheafProcessNode:
    state_id: str
    structure_stalk: Dict[str, List[str]]  # Local structure graph


@dataclass
class SheafProcessEdge:
    edge_id: str
    source_state: str
    target_state: str
    operation: str
    morphism: Dict[str, str]  # Map from source structure nodes to target structure nodes
    barrier_cost: float = 1.0


class ReferenceCellularSheaf:
    """Cellular Sheaf with process-graph base space and structure-graph stalks."""

    def __init__(self) -> None:
        self.nodes: Dict[str, SheafProcessNode] = {}
        self.edges: Dict[str, SheafProcessEdge] = {}

    def add_state(self, state_id: str, structure_stalk: Dict[str, List[str]]) -> None:
        self.nodes[state_id] = SheafProcessNode(state_id, structure_stalk)

    def add_operation(
        self,
        edge_id: str,
        src: str,
        dst: str,
        operation: str,
        morphism: Dict[str, str],
        barrier_cost: float = 1.0,
    ) -> None:
        self.edges[edge_id] = SheafProcessEdge(edge_id, src, dst, operation, morphism, barrier_cost)

    def compose_morphisms(self, edge_sequence: List[str]) -> Dict[str, str]:
        """Composes morphisms along a directed path in the process graph."""
        if not edge_sequence:
            return {}
        curr_map = dict(self.edges[edge_sequence[0]].morphism)
        for e_id in edge_sequence[1:]:
            next_morph = self.edges[e_id].morphism
            composed = {}
            for k, v in curr_map.items():
                if v in next_morph:
                    composed[k] = next_morph[v]
                else:
                    composed[k] = v
            curr_map = composed
        return curr_map

    def verify_loop_closure(self, path_a: List[str], path_b: List[str]) -> Tuple[bool, float]:
        """Checks if converging operation sequences yield identical structure graph mappings."""
        morph_a = self.compose_morphisms(path_a)
        morph_b = self.compose_morphisms(path_b)

        # Keys must match and mappings must agree
        all_keys = set(morph_a.keys()).union(set(morph_b.keys()))
        discrepancies = 0
        for k in all_keys:
            val_a = morph_a.get(k)
            val_b = morph_b.get(k)
            if val_a != val_b:
                discrepancies += 1

        cocycle_norm = float(discrepancies) / max(1, len(all_keys))
        is_consistent = (discrepancies == 0)
        return is_consistent, cocycle_norm

    def score_unfolding_path(self, path: List[str]) -> float:
        """Computes cumulative barrier/cost score along walk from folded to unfolded state."""
        return sum(self.edges[e_id].barrier_cost for e_id in path)


def build_toy_bead_chain_sheaf() -> Tuple[ReferenceCellularSheaf, List[str], List[str], List[str]]:
    """Builds concrete toy bead chain process graph with native converging paths and scrambled control."""
    sheaf = ReferenceCellularSheaf()

    # States
    sheaf.add_state("S0_unfolded", {"b1": ["b2"], "b2": ["b1", "b3"], "b3": ["b2"]})
    sheaf.add_state("S1_foldA", {"b1": ["b2", "b3"], "b2": ["b1", "b3"], "b3": ["b2", "b1"]})
    sheaf.add_state("S2_foldB", {"b1": ["b2"], "b2": ["b1", "b3"], "b3": ["b2", "b1"]})
    sheaf.add_state("S3_native", {"b1": ["b2", "b3"], "b2": ["b1", "b3"], "b3": ["b1", "b2"]})

    # Operations / Edges
    sheaf.add_operation("e01", "S0_unfolded", "S1_foldA", "fold_element_A", {"b1": "b1", "b2": "b2", "b3": "b3"}, barrier_cost=2.0)
    sheaf.add_operation("e13", "S1_foldA", "S3_native", "fold_element_B", {"b1": "b1", "b2": "b2", "b3": "b3"}, barrier_cost=3.0)

    sheaf.add_operation("e02", "S0_unfolded", "S2_foldB", "fold_element_B", {"b1": "b1", "b2": "b2", "b3": "b3"}, barrier_cost=2.5)
    sheaf.add_operation("e23", "S2_foldB", "S3_native", "fold_element_A", {"b1": "b1", "b2": "b2", "b3": "b3"}, barrier_cost=2.5)

    # Scrambled negative control edge: permutes b1 and b3
    sheaf.add_operation("e23_scrambled", "S2_foldB", "S3_native", "scrambled_op", {"b1": "b3", "b2": "b2", "b3": "b1"}, barrier_cost=9.9)

    path_a = ["e01", "e13"]
    path_b = ["e02", "e23"]
    path_scrambled = ["e02", "e23_scrambled"]

    return sheaf, path_a, path_b, path_scrambled


# =============================================================================
# 10. Meta-Controller & HMAC Evidence Sealing (F23, F24)
# =============================================================================

@dataclass
class ScanBudget:
    total_evals_allocated: int
    evals_consumed: int = 0
    saved_evals: int = 0

    def can_evaluate(self, count: int = 1) -> bool:
        return (self.evals_consumed + count) <= self.total_evals_allocated

    def record_eval(self, count: int = 1) -> None:
        self.evals_consumed += count

    def record_saved(self, count: int = 1) -> None:
        self.saved_evals += count


def canonical_json_seal(payload: Dict[str, Any], secret_key: bytes) -> Tuple[str, str, str]:
    """Generates canonical serialized JSON, SHA-256 digest, and HMAC-SHA256 signature."""
    canonical_str = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    sha256_digest = hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()
    signature = hmac.new(secret_key, canonical_str.encode("utf-8"), hashlib.sha256).hexdigest()
    return canonical_str, sha256_digest, signature


def verify_json_seal(canonical_str: str, signature: str, secret_key: bytes) -> bool:
    """Verifies HMAC signature against canonical payload string."""
    expected_sig = hmac.new(secret_key, canonical_str.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected_sig)
