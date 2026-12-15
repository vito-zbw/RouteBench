# Acceptance suite
Run offline tests on each commit. Create deterministic fake LLM, encoder, graph and clock. Block internet in fixture mode. Use at least 12 synthetic parent groups with unique documents, one shared evidence pair, mixed hop lengths and all three winning classes. Keep synthetic outputs out of study tables.

| Test | Expected result |
|---|---|
| Placeholder #1, #10, repeated and missing | Exact replacements, no partial match, reject forward references |
| Local idx 7 in two parents | Different text maps to different PID. Duplicate titles alone cannot resolve identity |
| Duplicate derived text across parents | Entire connected component is assigned once |
| Gold {a,b,c}, ranking [a,x,b,y,z] | Recall@2=1/3, @5=2/3, all-support=0 |
| "The Blue blue" vs "blue" | EM 0 and multiset F1 2/3 under fallback normalization |
| Fake query encoder | Padding ignored, known raw dot product wins, persisted IDs unchanged |
| Iterative repeated PID, STOP, same query and fourth round | No duplicate final IDs, counts match traces, earlier omitted support receives no credit |
| Graph two linked facts and distractors | Verified upstream v1 call path, known PID mapping, finite scores and documented empty-seed behavior |
| Timeout then malformed response | Bounded retries, both attempts logged, unknown usage nullable |
| Interrupt after 7 of 10 extractions | Exactly 3 remaining after resume. Changing prompt invalidates all affected keys |
| F1 [.49,.50,.9], latency [1,4,6] | Iterative label at .5, dense at .25, graph at .75 |
| All fail | Excluded from label fit, retained in policy evaluation, oracle cheapest |
| Constant winning class | Explicit constant baseline, no false trained multiclass claim |
| Shared build 10, HNSW 2, graph 8 | Joint build 20, never 30 |
| Replay overhead | 100 ms selected plan + 7 ms fresh routing = 107 ms |
| Negative/zero slope and crossing | Correct side, no divide by zero, integer tie handled |

Live gates: preflight server and exact model digest, compare 3 graph rankings with direct v1 execution using identical cached inputs, inspect five end-to-end traces and warmup exclusion. For Q questions require 3Q unique primary rows plus 5Q additional dense settings for complete sweep, excluding repeats. Check every PID, five unique results, finite metrics, nonnegative durations and reconciled call totals. Verify config hashes, all-fail denominators, no test access during tuning and paired bootstrap IDs. CI never downloads weights or touches real data.
