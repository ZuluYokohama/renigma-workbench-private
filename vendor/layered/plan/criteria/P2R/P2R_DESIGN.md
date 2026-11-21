# P2R design (DRAFT, not approved): window-free, data-type-agnostic slice stage

Status: draft for Blake's review. No code, no tuning, no held-out look. All test data referred to is SYNTHETIC.
Trigger: Blake's direction t49u (evidence/P2/BLAKE_DIRECTION_t49u.json), which supersedes options A/B/C of RCA_P2.md.
The P2 FAIL (TUNING_REPORT.md, RCA_P2.md) stays on record unchanged.

## 1. Plain language

Today the detector looks at each stream through fixed time windows (30 s wide, stepped 10 s). That choice is in seconds, so it means something different for every data type and sample rate, and P2 showed it builds in a 25 s blur. The new plan removes seconds from the engine entirely.

At ingestion every stream is turned once into a compact **slice**: a summary built only from the stream's own structure. For event streams the slice is the sequence of gaps between events, measured in units of the stream's own typical gap. For sampled values it is the values measured in units of the stream's own spread, plus how much they vary at each doubling of scale (2, 4, 8 ... samples), plus the relation weights between streams. Nothing in the slice is in seconds; the stream's own clock is kept alongside so results can be shown in real time units afterwards.

Change detection then works on the slice: a change is a place where the slice's structure shifts (gaps get more regular, variance at some scales jumps, a relation coefficient moves). It is found by an exact "best split" search that compares one-piece and two-piece descriptions and only accepts a split when the gain beats a penalty set by the amount of data (a count, not a time). Because every input is in the stream's own units, stretching time, shifting the clock or changing units cannot change the answer; a draft test checks exactly that.

The slice must also be **reversible enough**: from the slice alone we rebuild the stream's key statistics (its event count curve, its variance at each scale, its relation fit) and measure the error relative to the stream's own scale. This is the "back-engineering" check, and it feeds the P4 error-bound work. Windows survive only as optional view settings in the viewer.

**Block layout (Blake t50u, 2:00 PM CT).** The slice is not just a summary in memory; it is stored in blocks that mirror the network itself. Each relation (an edge of the network) gets one block, and each stream (a node) gets one block, holding its weights, gap sequence, multiscale coefficients, missing-value masks and provenance side by side in contiguous columns. A block can be loaded straight into compute or storage on its own, so one relation can be rebuilt without reading the whole stream, and the layout is the same in memory, on disk and on CPU/GPU. This block layout is an input to P3 (Network contract v1).

## 2. Precise appendix

### 2.1 The slice S(X) of one stream X
Notation: X has n items with clock values t_1 < ... < t_n (any unit) and, for sampled streams, values x_i (any unit).

- **Index axis.** All positions are item indices i = 1..n. A location is reported as an index; its clock value t_i is attached for display only.
- **Own time unit.** u = median of positive gaps Delta_i = t_{i+1} - t_i. Duplicate clock values (Delta = 0) are merged into one cell with a count, as in Bayesian Blocks (as Bayesian Blocks does for tied event times, Scargle et al. 2013). Dimensionless gaps g_i = Delta_i / u; log-gaps l_i = log g_i.
- **Own value unit.** For sampled values: centre c = median(x), scale s = 1.4826 * MAD(x); z_i = (x_i - c)/s. If s = 0 (constant or fully quantised channel) the channel is flagged constant and only the gap part is used (link to P4: the quantisation step from provenance becomes the floor for s).
- **Multiscale part.** Non-overlapping Haar details at dyadic scales L_j = 2^j samples, j = 1..J with J = floor(log2(n / m0)) where m0 is the minimum segment length below (so the coarsest scale still has m0 coefficients). This is the existing multiscale.haar_variance definition, already in sample units; only its fixed SCALES tuple becomes data-derived. For event streams the same is applied to the gap sequence l_i (scales in events).
- **Relation part.** For a related pair (a, b) on a shared index (the existing align step, run on the denser stream's own index, no resampling to a fixed rate), per-segment least-squares coefficient g and residual variance in units of s_b. Existing weights (weights.observed_weights) are carried as is.
- Stored per stream: (n, u, c, s, segment boundaries, per-segment sufficient statistics, per-scale Haar energies, relation coefficients). This is the "manifold slice" in Blake's words: a small object from which the stream's behaviour can be re-derived.

### 2.2 Change detection on the slice
Exact penalised segmentation (optimal partitioning with PELT pruning; Killick, Fearnhead and Eckley 2012), minimising sum of segment costs + beta * (number of changes). Costs, all invariant to t -> a t + b and x -> c x + d:

- **Gaps (event streams, C31b/C32 type):** Gaussian mean-and-variance cost on log-gaps l_i over the segment, C = k * (log(2 pi) + log(var_seg) + 1) (standard Gaussian segment cost, as used with PELT). Rescaling time adds a constant to every l_i, which cancels in var_seg. Poisson gaps have var(log) about 1.64; jittered periodic gaps have var near 0, so the C32 change is a large, sharp variance change at the event where it happens.
- **Values (C36 scale-only type):** per-scale variance-change cost on the Haar details at each scale j, summed over j (detects white -> random walk as a change in how variance grows with scale).
- **Relations (C30, C36 relation type):** segment regression cost k * log(residual variance of b on a) (scale-free because of the log).
- **Penalty beta:** dimensionless, from the data count only. Default beta = p * log(n) (BIC/SIC penalty, Killick et al. 2012), p = parameters added per change. Optional calibration (allowed only on practice seeds): choose the smallest multiplier giving null false-alarm rate <= the locked bound, as Scargle et al. 2013 do for ncp_prior as a function of N and the false-positive rate.
- **Minimum segment length:** m0 = max(2p + 2, ceil(log2 n)) items (a count).
- **Online mode (later, optional):** Bayesian online changepoint detection (Adams and MacKay 2007) on the same costs, constant hazard H = 1/lambda with lambda = n_seen / (1 + expected changes), i.e. in items, never seconds.
- **No fixed seconds anywhere:** the detector API takes no argument in time units; a static check enforces it (criterion P2R.7).

### 2.3 Reconstruction ("back-engineering") check
From the slice alone rebuild and compare, each error in the stream's own units:
- R_count: max_i |N_hat(i) - N(i)| / n, where N is the cumulative item count versus own-unit time and N_hat the piecewise-constant-rate rebuild from segment boundaries and rates (a Kolmogorov-type distance).
- R_scale: max_j |log2 E_hat_j - log2 E_j| over dyadic scales (E = Haar energy; E_hat from per-segment energies weighted by segment length).
- R_value: for sampled streams, residual variance of x around the piecewise model divided by s^2, compared with the same ratio of the true generator (synthetic only).
- R_relation: |g_hat - g_true| / |g_true| per segment (synthetic only).
P4 link: on real data, these ratios become the per-channel error bounds once the quantisation step and storage encoding from provenance are known (floor = step / s).

### 2.4 Windows move to the UI
viewer.ingest / viewer.demo get optional view parameters (window width and step, in the user's chosen unit) to draw rolling summaries computed from the slice. They never feed detection. The old windowed functions (dynamics.windows, regime_changes, variance_scale_series, couple with tol_s) stay in place for the original locked tests, which remain on record.

### 2.6 Block layout mirroring the network (Blake t50u; input to P3)
- **One block per network element.** Node block N(stream_id) for each stream; relation block R(relation_id) for each related pair (a, b). Block membership follows the network graph exactly: the set of blocks is the node set plus the edge set, so loading the network and loading the data are the same operation.
- **Stable ids.** stream_id and relation_id are content-derived and stable across runs: relation_id = sha256 of (stream_id_a, stream_id_b, relation kind, contract version), truncated for display only; stream_id from the existing provenance (source sha + channel spec), never from a filename. Ids are the keys used by the viewer, the evaluator and P3.
- **Columns in a relation block** (all length-prefixed, each column one contiguous buffer):
  - index columns: item index (int64) on the relation's shared index, and the stream clock (float64, own unit, display only);
  - interval columns: own-unit gaps g and log-gaps l (float64);
  - multiscale columns: Haar details per dyadic level j (one column per level, level count J in the header);
  - relation columns: per-segment boundaries (int64 indices), coefficient g, residual variance, weight (float64);
  - masks: validity bitmaps for every column (1 bit per slot, LSB order, 1 = valid), plus a mask for merged/tied items;
  - provenance: source sha, channel spec ids, own units (u, c, s), quantisation step if known (P4), engine and contract version, creation hash of the block's bytes.
- **Alignment and padding.** Every buffer starts on a 64-byte boundary and is padded to a multiple of 64 bytes, little-endian, matching the Arrow columnar format's recommendation for SIMD (AVX-512 register width) and cache use; the same rule keeps buffers directly usable for later GPU transfer (GPU use not planned; RTX 5070 stays reserved).
- **File form.** Blocks written end to end in one container with a footer index (block id -> byte offset, length, column directory), so a single relation is read by offset (memory-map, no full-stream read), like the Arrow IPC file format's footer of record-batch offsets. Arrow-compatible by construction (each block maps to one record batch with one schema per block kind), but the engine implementation is in-house numpy; pyarrow is not installed or adopted, and its license was not checked.
- **Round-trip rule.** load(write(block)) gives arrays bit-identical to the in-memory block, and rebuilding the relation (segments, coefficients, reconstruction metrics of 2.3) from the loaded block alone gives results identical to the in-memory rebuild.
- **Partial load rule.** Loading R(relation_id) reads only that block's byte range plus the footer, never the source stream or other blocks (verified by a read-tracking file wrapper counting bytes read).
- **P3 input.** The block kinds, column names, id scheme and footer become proposed sections of the P3 contract (criteria/P3 is not touched in this draft).

### 2.5 Sources (fetched 3 Nov 2026; section and equation numbers deliberately not cited)
- Killick R., Fearnhead P., Eckley I.A. (2012), Optimal detection of changepoints with a linear computational cost, JASA. arXiv:1101.1438, https://arxiv.org/abs/1101.1438 (PELT; penalised cost, BIC/SIC penalty, pruning, O(n^2) worst case).
- Adams R.P., MacKay D.J.C. (2007), Bayesian Online Changepoint Detection. arXiv:0710.3742, https://arxiv.org/abs/0710.3742 (run-length recursion, hazard function).
- Scargle J.D., Norris J.P., Jackson B., Chiang J. (2013), Studies in Astronomical Time Series Analysis VI: Bayesian Block Representations, ApJ. arXiv:1207.5578, https://arxiv.org/abs/1207.5578 (event, binned and point data modes; scale invariance of the event fitness; ncp_prior calibrated from N and false-positive rate).
- Fryzlewicz P. (2014), Wild binary segmentation for multiple change-point detection, Ann. Statist. arXiv:1411.0858, https://arxiv.org/abs/1411.0858 (window-free localisation; threshold sigma*sqrt(2 log T); sSIC). Considered as an alternative search; not proposed as primary.
- Apache Arrow Columnar Format, version 1.5 (docs for Arrow v26.0.1), https://arrow.apache.org/docs/format/Columnar.html (contiguous buffers, validity bitmaps, 64-byte alignment and padding for SIMD, IPC file footer for random access to record batches). Used as a layout reference only.
- Libraries (reference cross-checks only, not shipped; the engine implementation would be in-house numpy): ruptures, BSD 2-Clause (https://raw.githubusercontent.com/deepcharles/ruptures/master/LICENSE); astropy (bayesian_blocks), BSD 3-Clause (https://raw.githubusercontent.com/astropy/astropy/main/LICENSE.rst). Neither is installed; adding either needs Blake's approval.

## 3. Feasibility (honest)

**Reused:** intervals.EventSet and gap handling (but its tick quantisation default tick_s must become the stream's own resolution); multiscale.haar_variance (already in samples); weights.observed_weights; stream.align; the P2 synthetic generators and the p2_eval harness pattern (seed sealing, freeze, single look); run_amended for the v2 set.

**New:** slice builder; optimal-partition search with PELT pruning; three cost functions; reconstruction metrics; invariance harness; block writer/reader with footer index and read-tracking test (section 2.6); pipeline ops (op_slice, op_segments) replacing the windowed op_dynamics/op_variance/op_coupling path for the new outputs; viewer view-parameters; P2R evaluator. Rough size 1,300-1,800 lines (block layer adds about 300-400) including tests, all new files ruff/mypy-strict clean.

**Risks:**
1. Cost misspecification: log of exponential gaps is skewed, not Gaussian; the BIC penalty may give false changes on Poisson streams. Mitigation: penalty calibration on practice seeds (pre-registered), or the exact gamma/exponential cost.
2. Run time: optimal partitioning is O(n^2) worst case; fine for synthetic n of a few thousand, but long real streams (10^6 items) need pruning to work or dyadic pre-aggregation. Must be measured.
3. Relations need a shared index; aligning streams of different rates without a fixed resampling rate needs care (risk of reintroducing a hidden time unit).
4. Real data with ties, gaps, quantised or constant channels (MAD = 0) need the provenance floor from P4; P2R can only flag these for now.
5. K3/K5 references will change because dynamics outputs change: re-baseline needs Blake's approval (as in phases.json).
6. The original windowed tests (C30, C31b, C32, C36) will still fail under their own windowed definitions; they stay on record and the window-free versions are new, post hoc tests.
7. Block layout: fixing column names and ids now pre-empts P3; if P3 later changes them, P2R blocks need a version bump (contract version is in every block header). Alignment on Windows numpy needs explicit aligned allocation; memory-mapping must not copy.
8. One more tuning round plus one held-out look is still required; if the held-out look fails, the same failed -> rca path applies.

**Estimate:** about 4-6 build sessions (one more for the block layer) for code and tests, one practice tuning session (penalty calibration only), then the single held-out look. CPU only.
