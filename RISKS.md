# Decision log and recovery rules
Record timestamp, trigger, evidence, action, affected run IDs and remaining work for every deviation.

| Trigger | Action |
|---|---|
| Original release is hard to install | Isolate legacy worker, inspect imports, patch only executed path and compare ranking with upstream on fixtures. Never substitute current main silently. |
| Original data unavailable | Verify upstream mirrors against known IDs and hashes. Continue fixture tests and other tickets. If unverifiable, label any alternative cohort separately. |
| Legacy CUDA dependency | Use CPU equivalent with fixed small parity test. If parity fails, document graph blocker and deliver dense/iterative interim results with no three-way claims. |
| Extraction too slow | Apply scope ladder before spending the remaining time. Keep content-addressed cache, including partial progress. |
| Invalid triples or runaway generation | Inspect schema, stop reason and context. Repair prompts on train pilot only, then invalidate affected cache. |
| Disk or memory pressure | Pause at checkpoint. Remove duplicate temporary copies only after verifying durable originals. Reduce batches and concurrency. |
| Repeated server errors | Pause after three consecutive failed units, check server/model, then replay incomplete units with costs preserved. |
| No gold support mapping | Quarantine and report. Do not score unknown support as zero. |
| One winner or too few labels | Report distribution and constant policy. If any observed class has fewer than 10 train groups flag unstable fit. Never oversample before splitting. |
| Router loses | Compare oracle opportunity, class imbalance, per-type loss, timing noise and overhead. Report the negative result. |
| Deadline reached mid-run | Snapshot complete preordered batches, retain partial ledger and report missing cells. Future work uses a separately versioned analysis. |

For every report distinguish observed, replayed, extrapolated and unavailable values. Do not treat the original paper's quality or the example timing arithmetic as local measurements.
