# Two-day execution plan
Time boxes are deadlines for decisions, not predictions of throughput. Start with the full proposal. Treat the benchmark as the primary deliverable even if routing has no benefit.

| Elapsed | Critical work | Concurrent CPU-light work | Exit |
|---|---|---|---|
| 0–1 h | T00–01 environment, upstream checkout, model pull and source audit | Git ignores and smoke fixtures | Data and legacy paths identified |
| 1–4 h | T02–04 data, local adapter, legacy extraction through first small graph | Cost ledger and parser tests | Verified passage-to-graph-to-ranked-ID path and extraction ETA |
| 4–8 h | Begin resumable extraction if feasible. T05 dense and T06 iterative | T07 runner and evaluation | Timed pilot on train only, choose scope |
| 8–24 h | T08 graph/index and paired runs, alternate only at checkpoint boundaries | T09 router and T10 reports on synthetic rows | First complete balanced batch, revised ETA |
| 24–36 h | Expand in frozen batch order and run search sweep | Validate counts, evaluate validation and freeze choices | Largest sustainable complete cohort identified |
| 36–42 h | Finish pending paired batch, record routing overhead, lock deadline snapshot | T11 audit, fit and evaluate | Immutable held-out results and coverage |
| 42–48 h | T12 export tables, figures, limitations, reproduction instructions | Continue separately only if it cannot disturb measurements | Submission-ready snapshot and continuation command |

## Scope ladder
At hour 4 forecast extraction alone. At hour 8 reforecast all stages. Recompute hourly and at 24 and 36 hours. Reserve the last six hours. Record the selected tier, reason and denominator before looking at test scores.

1. Full local study. All 1,000 parents, all valid derived questions, full pooled corpus, locally constructed v1 graph, three plans, dense sweep, router and workload analysis.
2. Full corpus, bounded question count. If extraction fits but queries do not, select the largest feasible preordered prefix of parent groups. Preserve all children. Start with 100 parents if feasible, extend to 250, 500, 1,000. If fewer fit, use the largest complete balanced batch and mark exploratory.
3. If local extraction cannot fit, check for an authorized original v1 extraction artifact with exact corpus and passage mapping. If verified, use upstream graph construction and local online inference. Report as a separate reused-extraction study. Original extraction time/tokens are unknown. Use measured local sample projections only as scenarios. Do not assume any artifact exists.
4. If unavailable, run a bounded local study. Rebuild the shared corpus from ALL candidate paragraphs including distractors of a deterministic parent prefix, then rebuild every index on it. Pilot 25 parents and size upward using actual unique passage counts. Keep identical split membership. Report reduced distractor pool and small sample uncertainty prominently. Complete the original full study later under a different run ID.

Keep alternate dense answer evaluations ahead of optional extensions. If time runs short retain retrieval-only sweep and flag missing QA cells. Defer 2WikiMultiHopQA, neural router and external inference. Do not sacrifice a paired core to add them.

## Final package
Produce README reproduction steps, lockfiles, upstream patch and revision, manifests, split generator, CLI, tests, sanitized quality/cost tables, four plots, trained router bundle locally, and report.md. Include both negative results and deviations. The study is fully complete only when the original matrix passes audit. A deadline snapshot may be a pilot. Never combine two corpus sizes into one estimate.
