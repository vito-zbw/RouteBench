# Early prototype (superseded)

The first version of this project, from December 15 and 16, 2026: 25 MuSiQue questions,
their single-hop parts and 399 passages, run on a Mac with Ollama. It is kept for the
record. **None of its numbers are the paper's**, and its methods differ: raw inner-product
search, rank fusion in the iterative plan, and answers limited to 48 tokens. The paper's
two "preliminary test" remarks refer to it.

- `submission/`: the prototype's own report and figures
- `docs/`: its plans and work log, and `changes-for-the-full-study.md`, which explains
  what changed between it and the paper's runs (written on December 18, before those runs)
- `scripts/`, `configs/`: its drivers

The files were moved here unchanged, so the paths and commands inside them are those of
commit `6d3f9a6`.
