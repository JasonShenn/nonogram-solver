# Nonogram Solver

A from-scratch nonogram solver for the make.fun bounty `nonogram-solver-01-run-20261202`.

[![make.fun](https://make.fun/badge.svg)](https://make.fun)
[![make.fun bounty](https://make.fun/badge-bounty.svg)](https://make.fun/bounties)
[![make.fun live](https://make.fun/badge-live.svg)](https://make.fun)

Bounty page: https://make.fun/bounty/nonogram-solver-01-run-20261202

## What it does

Reads 10 nonogram puzzles (15–70 cells per side) from `/input/<id>/puzzle.txt` and
writes a `#` / `.` solution for each to `/output/<id>/solution.txt`, one line per
row, exactly the puzzle width. Runs as `node /bot/main.ts` with no npm packages,
no network, inside a 60-second total wall budget, 1 CPU, 512 MB.

## How it works

Everything is original code in a single file, `main.ts` (pure TypeScript, no
dependencies). The solver combines three layers:

1. **Line solver (exact).** For each row and column, a forward/backward dynamic
   program over the clue blocks enumerates every placement that fits the cells
   already fixed, and fixes any cell that is the same in all of them. Lines are
   re-solved only when one of their cells changes (dirty-line queue), and the
   process runs to a fixed point. A line with no fitting placement is a
   contradiction. A finished grid is always re-checked against every clue
   before it is accepted.
2. **Belief propagation (the workhorse for the 60–70 puzzles).** Each row and
   column clue is a factor over its cells; messages carry P(cell filled) from a
   weighted forward/backward pass over the clue automaton, damped at 0.5. The
   search decimates the near-certain cells (belief ≥ 0.999) in batches of up to
   32 and branches on the most certain cell, with the non-branch batch cells
   verified by propagation before they are committed. When fewer than 500
   cells are unknown, single-cell probing (try each cell both ways, keep what
   a contradiction proves) finishes the endgame exactly.
3. **Probing search (fallback for the small and mid puzzles).** When belief
   propagation fails on a puzzle of at most 2500 cells, a depth-first
   probing search (propagate + probe at every node, branch on the first
   unknown cell of the most constrained line) runs under a counted node/work
   budget.

Two retries cover the ways the first attempt can misfire, both discovered by
stress-testing random sets and both verified on the puzzles that triggered
them:

- **Fast failure → single-cell retry.** If the belief search dies in very few
  nodes, the root batch was poisoned: one wrong near-certain cell, fixed
  together with the rest, kills both branches of the root, and no amount of
  verification short of a full solve can see it (propagation and probing both
  pass it). Single-cell branching is fully backtrackable, so it recovers.
  Gated to big puzzles, capped at 300 nodes / 900 sweeps.
- **Thrash failure → damping retry.** If the search is cut off by its node or
  sweep budget, the 0.5 damping settled on a bad fixed point. One puzzle per
  run gets a full second attempt at damping 0.9, which sometimes lands on a
  realisable fixed point instead (it rescues two of the three thrash
  failures in the stress sets). The once-per-run bound is module state set
  in puzzle order, so the run stays deterministic.

If every layer fails, the puzzle still gets a validly formatted all-empty
grid (scores 0 for that puzzle) so the run as a whole stays in format.

## Determinism

There is no wall-clock cutoff anywhere. Every limit is a counted budget
(exact line solves, search nodes, BP sweeps, flips), the random choices use
fixed seeds, and ties break in row-major order. Two runs over the same set
produce byte-identical output (verified with `diff -r`).

## Measured results

Practice set (kit), this machine, `node main.ts`:

| set | score | wall |
| --- | --- | --- |
| practice (10/10) | 1,000,000 | ~17.8 s |

Random sets drawn with the kit generator (fresh seeds, same tier/density
distribution as the competition), same machine:

| seed | score | wall |
| --- | --- | --- |
| 101 | 1,000,000 (10/10) | ~33.1 s |
| 202 | 900,000 (9/10) | ~24.5 s |
| 303 | 1,000,000 (10/10) | ~26.6 s |
| 404 | 600,000 (6/10) | ~36.6 s |
| 505 | 1,000,000 (10/10) | ~26.0 s |

The 404 draw is the hard case: all four 60–70 puzzles resist both the
belief search and the retries, and the search thrashes on them. The typical
draw is 9–10/10. Small and mid puzzles solve in every set tested.

## Running it

```sh
node main.ts
```

It reads `MAKEFUN_INPUT_DIR` (default `/input`) and writes to
`MAKEFUN_OUTPUT_DIR` (default `/output`). No build step, no packages.

## Layout

- `main.ts` — the whole solver (line solver, belief propagation, probing
  search, retries, driver).
- `README.md` — this file.
- `LICENSE` — MIT.

## License

MIT. See `LICENSE`.
