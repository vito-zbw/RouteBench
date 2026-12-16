# Cost-aware routing for multi-hop retrieval

CSC2508 · Bounded MuSiQue experiment · December 16, 2026

## Abstract

We compared dense HNSW retrieval, iterative dense retrieval, and HippoRAG v1 using the same 399 passages and 89 queries from 25 MuSiQue parents. HippoRAG improved pooled answer F1 from 32.58% to 44.25% relative to dense. The gain came from derived single-hop queries. On original multi-hop questions it increased Recall@5 from 67.67% to 75.00%, while all three plans achieved 8.00% answer F1. Iterative retrieval matched dense Recall@5 on every query and used 6.6 times the mean online latency. A learned latency router selected dense for all six held-out queries, both in replay and in fresh requests. The evidence supports a retrieval–answering gap on this bounded cohort and shows no incremental benefit from the primary learned router over fixed dense.

## Design and execution

The full 1,000-parent extraction was projected at 42.21 hours from a 32-passage pilot. The bounded run used a deterministic 25-parent prefix with all candidate passages, including distractors. It retained 25 original questions and 64 resolved single-hop questions. Parent splits were 20/3/2, with 72/11/6 queries. The corpus was shared across all plans. Gold answers and support mappings were used after inference for scoring and router labels. Online policy features used question text only.

Dense uses pinned Contriever masked-mean embeddings, raw inner product and HNSW with M=32, construction ef=200 and search ef=64. Iterative uses that same dense index, up to four searches, model-generated follow-ups and reciprocal rank fusion. HippoRAG uses the pinned v1 graph and ranker with a local provider, a CPU portability patch, a synonym threshold of 0.8 and PageRank damping of 0.5. Passage extraction succeeded with the primary method for 385 passages and two repair protocols for the remaining 14. Every plan used a common local Qwen2.5 7B answer prompt over its five ranked passages. Dense called the model once, HippoRAG called it for query entity extraction and answering, and iterative called it for bridge generation and answering.

Retrieval scores use macro gold-support recall after collapsing equivalent passages. Answer scores use normalized exact match and token F1, maximizing over valid aliases. The matrix audit reconciled 267 complete cells, five distinct known passage IDs per cell and 466 online attempts with complete tokens and zero failures. Online timing includes the plan's retrieval and generation and excludes offline index construction.

## RQ1 · Strategy and search effort

| Plan | Recall@2 | Recall@5 | Answer F1 | Exact match | Mean online time | Calls | Input tokens | Output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 73.60% | 85.30% | 32.58% | 25.84% | 0.792 s | 89 | 72,856 | 320 |
| Iterative | 73.78% | 85.30% | 32.74% | 26.97% | 5.255 s | 199 | 169,518 | 6,968 |
| HippoRAG | 71.72% | 86.24% | 44.25% | 38.20% | 1.564 s | 178 | 76,285 | 1,420 |

The pooled paired F1 difference of HippoRAG versus dense was +11.67 percentage points. A 2,000-draw bootstrap over parent groups gave a descriptive 95% interval of approximately +4.4 to +19.1 points. The test split alone contains two parents. The all-query estimates describe the bounded cohort.

HippoRAG's derived single-hop F1 was 58.41% versus 42.18% for dense. On original questions, HippoRAG retrieved every support for 12 of 25 queries versus 10 for dense and iterative. Ten of HippoRAG's 12 fully supported answers still scored zero. Across the four original four-hop queries, HippoRAG improved Recall@5 from 31.25% to 68.75% and all answers scored zero. Iterative retrieval preserved dense Recall@5 on every query and took longer on every query.

![Answer F1 by query cohort](figures/quality.svg)

The separate dense sweep reused the frozen corpus, Contriever, insertion order and index settings. It checked save/reload ranking parity and compared with exact inner-product top five. Search times are medians across queries of 15 repeated single-query searches per setting, excluding encoding and generation.

| ef | Exact top-5 overlap | Recall@5 | Median search | Historical QA reusable |
|---:|---:|---:|---:|---:|
| 8 | 93.26% | 80.62% | 55.0 µs | 62/89 |
| 16 | 97.98% | 82.49% | 80.4 µs | 82/89 |
| 32 | 100.00% | 85.30% | 111.1 µs | 89/89 |
| 64 | 100.00% | 85.30% | 139.3 µs | 89/89 |
| 128 | 100.00% | 85.30% | 156.0 µs | 89/89 |
| 256 | 100.00% | 85.30% | 165.2 µs | 89/89 |

Identical ordered passage IDs permit historical QA reuse; ef=64 contributes the original QA observation once. The 27 changed cells at ef=8 and seven at ef=16 have retrieval results only. The difference between ef=32 and ef=64 is about 28 microseconds of warmed search on this corpus. Online latency is measured in seconds, so the search saving is unlikely to materially affect this setup. The larger-corpus effect remains open.

![Recall and exact overlap by search effort](figures/search-effort.svg)

## RQ2 · Learned routing and fresh replay

The primary label was the cheapest measured successful plan at answer F1 ≥ 0.50. This yielded 19 dense, 15 HippoRAG and zero iterative training labels; 38 training queries had no qualifying plan. A standardized L2 multinomial logistic model used frozen Contriever vectors and word count. We compared four regularization values with balanced and unweighted fits. SciPy implemented the objective because scikit-learn installation was blocked. Validation selected balanced C=0.01, then the policy was hashed before evaluating test replay. The validation quality margin was one percentage point below the best fixed policy.

| Policy | Validation F1 | Test F1 | Test replay mean latency |
|---|---:|---:|---:|
| Fixed dense | 25.32% | 83.33% | 0.736 s |
| Fixed iterative | 25.32% | 83.33% | 5.384 s |
| Fixed HippoRAG | 34.42% | 66.67% | 1.547 s |
| Word-count heuristic | 34.42% | 83.33% | 0.899 s |
| Learned latency router | 25.32% | 83.33% | 0.748 s |
| Cheapest-success oracle | — | 83.33% | 0.639 s |

The learned policy missed the validation quality gate by 8.09 points relative to the minimum 33.42% F1. Its test routing agreed with four of five labelable examples and selected dense for all six. The heuristic passed validation and cut mean latency from 1.529 s to 0.969 s, then matched fixed dense test F1 at higher latency. Both policies incurred routing overhead. At the 0.75 labeling threshold the learned router passed validation and matched dense test F1 at 0.843 s. The token-cost policy passed validation and scored 66.67% at 1.488 s on test. The 0.25 threshold and call-cost policies picked dense for all six test queries. The historical test replay bootstrap for the primary router against validation-selected HippoRAG returned +0 to +33.33 points F1 and 40.60% to 63.46% latency savings. With two clusters, that interval describes the observed test groups. Fixed dense already provided the same quality and lower replay latency than the router.

One fresh local replay matched the historical plan choices, rankings and raw answers on all six questions. It used six successful model calls, 6,296 input tokens and 31 output tokens. Mean elapsed time was 1.742 s with 49.4 ms measured routing. Historical dense ran at 0.736 s and replay added about 12.1 ms routing. Fresh replay had no same-session fixed-dense control. Cross-run timing differences include execution conditions beyond routing overhead.

![Replay latency and answer quality for selected policies](figures/router.svg)

## RQ3 · Build costs and workload scenarios

| Stage | Accounted time | LLM input tokens | LLM output tokens |
|---|---:|---:|---:|
| Dense cold construction, including encoder load and passage embeddings | 21.30 s | 0 | 0 |
| Bounded extraction, recorded RPC time including repairs and failed attempts | 5,515.37 s | 407,740 | 141,045 |
| Graph rebuild from frozen extractions, including phrase encoding | 22.84 s | 0 | 0 |

Extraction totals cover 855 recorded attempts, including 44 failures. The RPC sum excludes time between calls, orchestration and interruption downtime. Graph rebuild ran in a fresh directory from the frozen extraction and excludes extraction. Dense and graph rebuild measurement sessions briefly overlapped, so these build timings are descriptive. The serialized HNSW index was 1,335,804 bytes. Graph build output and vector files occupied 92,978,688 bytes, including intermediate files and staged extraction. Compare file footprints with those contents in mind.

For multi-hop share p, query time, LLM tokens, and F1 are linear mixtures of the measured original and derived query means. The modeled total is accounted build plus N times mean online cost. Dense and iterative share one index. HippoRAG requires extraction and graph construction. Dense passage embeddings and HippoRAG phrase embeddings are distinct artifacts. A router prepared to select dense or HippoRAG incurs the union of those builds even if every observed test choice is dense. That union is about 5,559.51 accounted seconds and 548,785 build LLM tokens. Router fitting and feature preparation were not separately timed; the union excludes them. Label acquisition is a separate cold-start charge of 541.75 measured online seconds and 262,512 LLM tokens for the 72 training triplets, with index construction already counted.

| Plan | Modeled F1 at 30% multi-hop | Online s/query | Online LLM tokens/query | Accounted seconds at 10,000 queries |
|---|---:|---:|---:|---:|
| Dense | 31.93% | 0.790 | 822.6 | 7,923 |
| Iterative | 32.08% | 5.270 | 1,981.4 | 52,719 |
| HippoRAG | 43.29% | 1.572 | 873.6 | 21,259 |

At that mix, HippoRAG first becomes strictly cheaper than iterative at **1,492 requests in accounted time** and **496 requests in LLM tokens**. These are calculations from measured stage totals, not timed long-running workloads. Dense remains cheaper than either strategy in time and tokens at this mix. At all-original workload, graph and dense have the same measured F1, with dense cheaper in time and tokens. The primary router's observed six-query mix was identical to dense and added overhead. Its observed behavior offers no route to recovering the extra build cost through query savings. CSV scenarios enumerate all eleven mixes and powers-of-ten request volumes.

![Build plus online workload cost at 30 percent original multi-hop queries](figures/workload.svg)

## Limitations and conclusion

The prefix corpus reduces distractor diversity and the original query set is small. Queries derived from the same parent are dependent. Offline cost reconstruction combines a historical recorded extraction ledger with later cold builds. The live repeat covers the primary router only, and changed alternate-effort QA cells remain pending. Local model, prompt repairs, the similarity graph, and the corpus size differ from published HippoRAG evaluations. The full 1,000-parent experiment remains outside this submission.

Dense is the lowest-cost fixed plan measured here. HippoRAG improved support retrieval for original multi-hop questions while the shared answer model continued to miss most answers. On derived questions HippoRAG yielded higher answer quality. The routing experiment did not improve on fixed dense on the small held-out test. Together these findings distinguish evidence retrieval, answer quality, and end-to-end cost in this bounded benchmark.

## Reproducibility and references

See [README.md](README.md) for commands and artifact boundaries, and [manifest.json](manifest.json) for run hashes and denominators. The pinned upstream implementation, model and study references are listed in [SOURCES.md](../SOURCES.md). Supporting aggregate tables are [benchmark.csv](benchmark.csv), [dense-sweep.csv](dense-sweep.csv), [router-test.csv](router-test.csv), [workload.csv](workload.csv), and [crossings.csv](crossings.csv).
