# GPU session 1

NVML board power integrated over each window. Run on 2026-11-08.

| | |
|---|---|
| Dispersion D_J | 26, 95% interval 17.4 to 46.7 |
| Reference-kernel CV | 0.249 (limit 0.10) |
| Median foreign load | 4.30 cores |
| Session quality | Invalid: reference-kernel CV 0.249 exceeds 0.10 |
| Hypothesis verdict | `LIMITED_BY_INSTRUMENTATION` |
| Energy source | `measured_nvml_power_integrated` |

| File | Contents |
|---|---|
| `metrics.json` | Every number of the session: dispersion, pairs, ledger models, uncertainty, ablations, hypotheses and provenance |
| [`figures/`](figures/) | Figures, raw power samples and run log |
| [`paper/`](paper/) | `numbers.tex` for this session |

The raw data's SHA-256 is recorded in `metrics.json`; `reanalyze` refuses to run if it does not match.

Part of [GAI-001](../../../README.md). Problem card: [GAI-001](../../../PROBLEM.md).
