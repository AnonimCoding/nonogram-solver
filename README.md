# Nonogram Solver — make.fun bounty entry

A deterministic nonogram (paint-by-numbers) solver in a single TypeScript
file, `main.ts`, run with Node 22 as `node main.ts`. It reads every puzzle
in `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`) for a whole set of
10 puzzles in one run, inside the 60-second wall budget.

## Method

- **Exact line solving** by forward/backward DP over block placements.
  The DP counts placements, so each solve also yields per-cell fill
  probabilities and per-line placement totals.
- **Constraint propagation** to a fixed point over dirty rows/columns.
- **Probing** at the root (work-capped): every unknown cell tried both
  ways; a contradicting value is ruled out, cells both trials agree on
  are set. The most constrained line is also probed at shallow search
  depths.
- **Depth-first backtracking search**, propagating at every node.
  Branching is on a whole line when it has few placements (each placement
  tried in turn), otherwise on the most informative unknown cell of the
  most constrained line (fill probability closest to 1/2, likelier value
  first).

All decisions are deterministic — no randomness, no wall-clock decisions
in the search (work is counted in line solves, with a global work cap for
the whole set) — so two runs write byte-identical output.

## Practice set score

6 of 10 puzzles solved (i001–i006), score 600,000 — above the house
baseline line-guess 1.0.0 (200,000).

## Local check

From the unpacked kit:

```sh
node cli/makefun.mjs grade-local --kit . --bot <repo> --driver process
```
