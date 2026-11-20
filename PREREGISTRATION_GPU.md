# Preregistration: GAI-001 JouleLedger, GPU edition

`GAI-001`

A separate protocol for a Colab GPU runtime. It reuses the CPU panel and thresholds, and it has its own hash. Its results go to `results_gpu/` and never replace the CPU results.

The text between the FROZEN markers, together with `config.gpu.yaml`, is hashed. Never edit the block after freezing.

<!-- FROZEN:BEGIN -->
## Research question

When learning workloads execute an equivalent number of logical arithmetic operations, how much does their GPU board energy consumption differ, and can an uncertainty-calibrated ledger predict those differences better than FLOP count alone?

## Scope of every energy claim

Energy here means GPU board energy from NVML: the cumulative counter where supported, otherwise integrated power samples, with distinct source tags. It excludes the host CPU, host memory, storage and power conversion. No claim is made about wall power, and GPU results are not added to or treated as the same quantity as CPU package results.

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
- Controlled: FLOP budget 6.15e9, one GPU, fp32, batch 64.
- Expected direction: low-arithmetic-intensity families (W4, W5) have the highest e(w).
- Primary statistic: D_J, with a 95% percentile block-bootstrap interval.
- Test: the decision rule below, plus a simulated null of equal family means.
- Minimum meaningful effect: D_J = 1.5.
- Supported: D_J >= 3 and interval lower bound >= 2.
- Refuted: D_J < 1.5 and interval upper bound < 3. FLOPs would then be an adequate proxy on this hardware.
- Inconclusive: anything else.

Thresholds come from the original proposal, which targeted this class of GPU, and match the CPU edition so the editions compare. An inconclusive or refuted outcome is an acceptable result.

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

Warm-up of 120 s, then one unmeasured pass per condition. Windows of at least 3 s, aligned to counter updates. Work is synchronized at each window end, so queued kernels are counted. The GPU model, driver and CUDA version are recorded.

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
- Median foreign host CPU use during windows exceeds 1.5 cores.

An invalid session is reported, not hidden. If physical energy is unavailable, H1 to H5 are not evaluated and the run is resource profiling only.

## Compute budget

One Colab GPU session. Target under 90 minutes, and under 4 GB of GPU memory.

## Measurement limitations

NVML has no external calibration here, so absolute accuracy is unresolved. Small kernels may be dominated by launch overhead, which is part of what the board consumes. Results apply to one GPU model in one session.
<!-- FROZEN:END -->

## Amendments

### Amendment 1, 2026-11-08, before any GPU data

1. Hardware. The protocol may also run on a local GPU, not only on a Colab runtime. The first local run uses an NVIDIA GeForce RTX 5070 Ti Laptop GPU. The device is recorded with every result.
2. Foreign load. The limit on median foreign host CPU use changes from 1.5 to 10 cores, matching CPU Amendment 1, for the same measured reason.
3. Priority. The process runs at high scheduling priority, matching CPU Amendment 2.
4. Baseline. The assumed board power for the time-times-power baseline changes from 70 W, a T4 value, to 95 W, the enforced power limit NVML reports for the local GPU.
5. Sensor order. The sensors are validated in turn and the first that passes is used. On the local GPU, the NVML cumulative energy counter disagreed with NVML's own power readings by a varying factor, and implied hundreds of kilowatts. It is expected to fail validation, leaving integrated power samples, tagged `measured_nvml_power_integrated`.

Hypotheses, thresholds, design and analysis are unchanged.
