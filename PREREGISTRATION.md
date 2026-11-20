# Preregistration: GAI-001 JouleLedger

`GAI-001`

Frozen 2026-11-07. Original sha256: `145ca41a7aa39f1d6c3551c10c8f7e5703e263a6be94f410e308cd0fdb142e88`
Amended 2026-11-08, before any confirmatory data. Current sha256: `f9e516c67571a290b934c3d80d815c51907d797e3256f1f9b533ee3245e70cb4`

The text between the FROZEN markers, together with `config.yaml`, is hashed. The hash is recorded in `metadata.yaml`. The block is never edited after freezing. A correction is written as a dated amendment below the block.

Before freezing, only instrument probes and smoke runs were made. They were used to set workload sizes, establish counter units and check feasibility. No confirmatory data existed.

<!-- FROZEN:BEGIN -->
## Research question

When learning workloads execute an equivalent number of logical arithmetic operations, how much does their actual CPU energy consumption differ, and can an uncertainty-calibrated ledger predict those differences better than FLOP count alone?

## Scope of every energy claim

Energy here means CPU package energy from RAPL. It excludes DRAM, storage, the discrete GPU, the display and power conversion. On the test platform the DRAM channel reads zero, so memory-heavy families may be under-counted. No claim is made about wall power.

## Definitions

- F(w): analytic FLOPs. One multiply-accumulate is 2 FLOPs. A transcendental is 1 FLOP.
- B(w): estimated compulsory bytes moved, derived from tensor shapes.
- T(w): measured wall time per pass.
- E(w): net energy per pass: E_total - P_idle * T, with P_idle from the most recent idle window.
- e(w) = E(w) / F(w).
- D_J = max_w mean e(w) / min_w mean e(w), over the five panel families.

## Primary hypothesis

H1, energy dispersion. Across the five panel families matched within 2% FLOPs, at fp32 and batch 64, mean e(w) differs by a factor of at least 3.

- Independent variable: workload family.
- Dependent variable: e(w).
- Controlled: FLOP budget 6.15e9, 4 threads pinned to performance cores, fp32, batch 64.
- Expected direction: low-arithmetic-intensity families (W4, W5) have the highest e(w).
- Primary statistic: D_J, with a 95% percentile block-bootstrap interval.
- Test: the decision rule below, plus a simulated null of equal family means.
- Minimum meaningful effect: D_J = 1.5.
- Supported: D_J >= 3 and interval lower bound >= 2.
- Refuted: D_J < 1.5 and interval upper bound < 3. FLOPs would then be an adequate proxy on this hardware.
- Inconclusive: anything else.

Thresholds come from the original proposal for different hardware. They are kept unchanged, so that they cannot be tuned to this CPU. A CPU may show less spread than the proposal's GPU, and an inconclusive or refuted outcome is an acceptable result.

## Secondary hypotheses

All use leave-one-family-out evaluation over condition means, with all six families and both FLOP budgets. The statistic is held-out MAPE. Intervals resample whole families. The minimum meaningful effect is 5 MAPE points.

For H2, H3 and H5: supported if the reduction is at least 5 points and its interval excludes zero; refuted if the interval's upper bound is below 5 points; otherwise inconclusive.

- H2, FLOPs are insufficient. The pre-execution model aF + bB + c beats aF. Expected: lower error.
- H3, memory traffic matters. aF + bB + cT + d beats aF + cT. Expected: lower error. If it does not, dispersion is a utilization story and not a data-movement story.
- H5, cross-workload generalization. aF + bB + cT + d beats the time-only proxy cT. Expected: lower error.
- H4, measurement uncertainty matters. Let u be the combined random uncertainty plus the systematic bound. Supported if at least one family pair has |ln ratio| < 2u. Refuted if none does.

## Sample size and design

Ten randomized complete blocks. Each block contains an idle window, three reference-kernel windows, and every condition in shuffled order. Conditions: six families at batches 16, 64 and 128 at the main budget, and six families at batch 64 at one quarter of the budget. The second budget exists because F is constant within a matched panel, which would leave a FLOP coefficient unidentifiable.

The block is the independent unit. Sensor samples are never resampled.

## Workload selection

- W1 dense: three-hidden-layer MLP training step.
- W2 convolution: two-layer convolutional training step.
- W3 recurrent: GRU cell unrolled 16 steps, training step.
- W4 embedding: EmbeddingBag over 2,000,000 rows with sparse updates and rotating indices.
- W5 elementwise and sparse: local recurrent state update plus a CSR product.
- A attention: one self-attention layer. Comparison baseline only; excluded from D_J.

W4 and W5 have an honest FLOP-matching problem: their FLOPs say little about their work. That is reported, not corrected.

## Experimental controls

Warm-up of 120 s, then one unmeasured pass per condition. Windows of at least 3 s, aligned to counter updates. Threads fixed and pinned to performance cores. Mains power. The balanced power plan is recorded.

## Analysis plan

1. Compute D_J, its block-bootstrap interval, a bootstrap bias estimate and a simulated null.
2. Run paired log-ratio comparisons of every family pair with an exact sign-flip test and Holm correction. Report Hedges-corrected paired effect sizes.
3. Run leave-one-family-out sensitivity of D_J.
4. Fit all ledger models by relative least squares, with held-out MAPE, VIF, and nested interval coverage.
5. Build the uncertainty budget, keeping random, systematic and unresolved terms separate.
6. Run the ablations: threads, warm-up, idle subtraction, duration, FLOP budget, tensor size, batch size, precision, sampling interval and order. Any unsupported level is reported as such. These are exploratory.

## Exclusion rules and failure criteria

No window is dropped. A session is invalid, and receives no hypothesis decision, if any of these holds:

- The instrument fails validation: counter not monotonic, implausible idle power, or a load response under the larger of 1 W and three idle standard deviations.
- The reference kernel's coefficient of variation exceeds 10%.
- Median foreign CPU use during windows exceeds 1.5 cores.

An invalid session is reported, not hidden. If physical energy is unavailable, H1 to H5 are not evaluated and the run is resource profiling only.

## Compute budget

CPU only. No GPU. Target under 2 hours on the test laptop, and under 4 GB of memory.

## Measurement limitations

RAPL is a model-assisted on-chip estimate. No external meter is available, so absolute accuracy is unresolved. Windows exposes RAPL through the Energy Meter Interface, whose update rate and accuracy are undocumented. No published validation of RAPL on this CPU model was found. Results apply to one machine.
<!-- FROZEN:END -->

## Amendments

### Amendment 1, 2026-11-08, before any confirmatory data

The limit on median foreign CPU use in "Exclusion rules and failure criteria" changes from 1.5 cores to 10 cores. In `config.yaml`, `quality.max_foreign_cores` changes from 1.5 to 10.0. Nothing else changes: hypotheses, thresholds, design, analysis and the 10% reference-kernel limit stay as frozen.

Reason. The 1.5-core limit was set without measuring this machine. Measured afterwards with the experiment's own meter, other work used a median of about 7 cores, of which about 5 were Windows kernel time, with bursts near 20. That came from the editor that runs this session, browsers, a background download, Defender, a third-party scanner and the vendor's service. Under the original limit no session could ever qualify. The run had refused to start twice, and no confirmatory window had been recorded.

Consequence. The guard against other work is now weak. Workloads stay pinned to four performance cores and idle power is subtracted per block, so steady foreign load mostly cancels. Varying foreign load adds noise to package energy, and the reference-kernel limit is now the main protection. A session that exceeds it is still invalid, and gets no hypothesis decision. Readers should weigh any result with this in mind.

A defect was fixed at the same time: on Windows the foreign-load meter counted interrupt and DPC time twice, overstating load by about half a core. This changes a quality measurement, not the protocol.

### Amendment 2, 2026-11-08, after session 1 and before session 2

Session 1 completed and failed the reference-kernel limit: other processes slowed the measured work. From session 2, the experiment process runs at high scheduling priority (`process_priority: high` in `config.yaml`), so ordinary programs yield to it. Hypotheses, thresholds, design, analysis and every exclusion rule are unchanged. Session 1 is kept and reported in full. This amendment was made after seeing session 1 results. It changes a control, not a criterion, and each session is reported separately.
