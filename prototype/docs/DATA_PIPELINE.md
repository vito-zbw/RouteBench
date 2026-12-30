# Data preparation contract
1. Inspect the pinned HippoRAG 1 release, README, download scripts and dataset directory. Locate the authors' MuSiQue answerable dev selection and pooled passages. Save origin, revision, byte counts, SHA-256, license and download command to data_manifest.json. Validate 1,000 unique parents and compare against 11,656 published passages. If counts differ, investigate version, duplicated texts and title handling. Never sample another 1,000 and call it the released set.
2. If decompositions or aliases are missing, join original MuSiQue answerable dev JSONL by source ID. Verify question, answer and support identities. Where IDs differ, use unique exact normalized question plus answer and candidate evidence to verify, then save a crosswalk. Quarantine ambiguous joins. Never use fuzzy matches without review.
3. Keep original paragraph boundaries, titles and order. Use released passage IDs or stable corpus row IDs tied to the corpus hash. Map each parent-local paragraph idx to global ID by released mapping or unique title and text, normalizing Unicode NFC and whitespace for matching only. Check collisions, identical duplicates, missing supports and graph row order. Preserve equivalent IDs for duplicate passages without counting the same support twice. No title-only matching.
4. Parent gold is the distinct supporting set from is_supporting. Cross-check the decomposition's paragraph_support_idx values. For each ordered step, substitute each #<integer> with the referenced earlier gold answer, using a regex over full integers and a step-ID map. Handle multiple references and repeated use. Reject cycles, missing references, empty answers and dangling placeholders. Use the step answer and its own support paragraph, never the parent's full support set. Keep unmodified raw texts separately.
5. Example fixture: step 1 asks "Who wrote River?" with answer "Ada Lee", support 7. Step 2 asks "Where was #1 born?" with answer "Oslo", support 3. Emit two single-hop questions including "Where was Ada Lee born?" and one original parent. Only the parent has both supports. Mark singles as gold-conditioned. They measure standalone retrieval, not predicted decomposition quality.
6. Produce public-to-retriever queries(qid,parent_id,text) and isolated evaluation records(qid,kind,hop_count,step_id,answers,support_ids,split). Use stable IDs such as p123/m and p123/s2. Report number of parents, steps, unresolved cases and type counts. Fail full-study validation on unresolved required rows. Never silently exclude errors.
7. Group by parent. Union parent groups sharing identical normalized question texts to prevent duplicate train/test questions. Inspect giant components and report residual overlap of passages, entities and answer strings. Shared unsupervised corpus is intentional. Seed 42, assign components approximately 70/15/15 train/validation/test balancing parent hop counts via greedy deficit assignment with stable hash tie-breaks. Verify disjointness and save immutable split hash.
8. Within split and hop strata, sort components by seeded hash and interleave proportionally for nested batches. Preserve connected groups, recording actual sizes. Make prefixes before computing outcomes. A smaller corpus requires a new corpus ID and graph. Never give any plan per-question candidate lists. Each sees the entire selected pool.

## Prepare the pinned release

Run from the repository root. The output directory must be new. Use a private
artifact directory, such as the ignored `artifacts/` directory in the checkout.

```sh
uv run python -m routebench.data.prepare --source "$HOME/HippoRAG-v1/data" \
  --output artifacts/musique-v1
```

The source files are hash-checked. In this release, `#n` refers to the
one-based position of an earlier decomposition step. Original step IDs remain
in the pinned source. Index builders consume `corpus.json` and retrieval uses
`queries.json`. Keep `evaluation.json` and `support_map.json` on the scoring
side. Use `equivalent_pids.json` to canonicalize duplicate support hits and
`split.json` to select complete components in frozen order. The manifest records
the output hashes and split coverage. Entity overlap remains pending graph extraction.

For a bounded study, add `--parents 25` and use a fresh output directory.
The count is a minimum because the prefix retains complete connected components.
The reduced corpus preserves original passage IDs and row order and includes every
candidate passage from the selected parents, including distractors. Rebuild each
index against that corpus and record its manifest separately.
