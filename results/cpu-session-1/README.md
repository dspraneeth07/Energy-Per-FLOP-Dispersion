# CPU session 1

RAPL package energy, normal process priority. Run on 2026-11-08.

| | |
|---|---|
| Dispersion D_J | 93.6, 95% interval 55.8 to 148 |
| Reference-kernel CV | 0.782 (limit 0.10) |
| Median foreign load | 4.56 cores |
| Session quality | Invalid: reference-kernel CV 0.782 exceeds 0.10 |
| Hypothesis verdict | `LIMITED_BY_INSTRUMENTATION` |
| Energy source | `measured_windows_emi_rapl_pkg` |

| File | Contents |
|---|---|
| `metrics.json` | Every number of the session: dispersion, pairs, ledger models, uncertainty, ablations, hypotheses and provenance |
| [`figures/`](figures/) | Figures, raw power samples and run log |
| [`paper/`](paper/) | `numbers.tex` for this session |

The raw data's SHA-256 is recorded in `metrics.json`; `reanalyze` refuses to run if it does not match.

Part of [GAI-001](../../../README.md). Problem card: [GAI-001](../../../PROBLEM.md).
