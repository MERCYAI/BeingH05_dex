# Results

Project-reported results on the original DexJoCo `rand_obj` tasks. The baseline uses the full Being-H0.5 action slots; the expert version adds an Action U-Net-inspired multiscale adapter and a separate hand action expert. Both use the evaluation protocol below, with **50 episodes per task and model**.

| Task | Baseline (%) | Multiscale + hand expert (%) |
|---|---:|---:|
| Click a mouse | 72 | 78 |
| Fold glasses | 66 | 70 |
| Hammer a nail | 74 | 78 |
| Lift a bucket | 86 | 88 |
| Use tongs | 46 | 64 |
| Water a plant | 82 | 88 |
| **Single-arm average** | **71.00** | **77.67** |
| Bimanual assembly | 10 | 16 |
| Tower of Hanoi | 36 | 40 |
| Microwave cooking | 82 | 82 |
| Take a photograph | 42 | 52 |
| Unlock an iPad | 30 | 36 |
| **Dual-arm average** | **40.00** | **45.20** |
| **All 11 tasks** | **56.91** | **62.91** |

At 50 episodes per task, the reported percentages correspond to **313/550** successes for the baseline and **346/550** for the expert, a difference of **6.00 percentage points**. The expert totals are 233/300 for single-arm tasks and 113/250 for dual-arm tasks. Aggregating these counts gives **62.91%**; rounding the single-arm mean to 77.7% before aggregation would instead give 62.93%.

## Evaluation

The controller uses asynchronous, timestamp-aligned action chunks with a horizon of 16, a nominal replanning interval of 4 control steps, and 4 flow steps. For overlap length `L` and zero-based position `k`, the new arm translation weight is `(k + 1) / (L + 1)`, and rotation uses SO(3) interpolation with the same weight. The new hand action weight is `max(0.5, (k + 1) / (L + 1))`. New actions beyond the overlap are appended directly. See the [evaluation guide](../evaluation/README.md) for commands and timing details.

## Result provenance

These are **project-reported values**. Raw episode records were not audited for this release; success counts are derived from the reported percentages. Historical checkpoint identities, continuation history, and rerun selections have not been fully documented, so unverified fields remain null in the JSON file. The fresh 50k-step training configurations do not guarantee reproduction of these historical scores.

- [task_results.csv](task_results.csv): per-task percentages and derived success counts.
- [results.json](results.json): aggregates, protocol details, and provenance status.
