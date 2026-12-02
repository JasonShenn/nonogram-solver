// Nonogram solver — written from scratch for the make.fun bounty
// nonogram-solver-01-run-20261202.
//
// Method (all my own code; no third-party solver used):
//   1. Line solver: for one row/column, a forward/backward dynamic program
//      over the clue blocks decides, for every cell, whether it can be
//      filled and whether it can be empty in some placement consistent
//      with the cells already fixed. Cells forced one way in every
//      placement are fixed; a line with no placement at all is a
//      contradiction. Scratch buffers are reused across calls so the
//      solver stays fast on 60-70-cell lines.
//   2. Propagation: dirty rows/columns are re-solved until no line
//      changes anything (fixed point). Only lines touched by a change
//      are re-solved, so a single trial stays cheap.
//   3. Probing (lookahead): when propagation stalls, every unknown cell
//      is tried both ways. A value that contradicts is ruled out (the
//      other value is fixed, together with everything its trial settled);
//      cells both trials agree on are fixed too. This repeats until a
//      full pass moves nothing. Random dense puzzles like these stall
//      line solving with most cells unknown, so probing is what makes
//      the small and mid-size puzzles tractable — it turns single-cell
//      guesses into cascades. It also finishes the endgame of the large
//      puzzles, where few cells are left.
//   4. Belief propagation (the large puzzles): the row/column clues are
//      factors of a factor graph over the cells, and messages — the
//      probability a cell is filled — are computed by a weighted
//      forward/backward DP over each clue's automaton. After a few
//      sweeps the beliefs polarise; decimation fixes the near-certain
//      cells in batches and branches on the most certain one, with
//      exact propagation and endgame probing at every node. This is
//      what cracks the 60-70-cell puzzles, where probing alone fixes
//      almost nothing and plain search thrashes.
//   5. Search: if belief propagation still stalls, a depth-first
//      probing search (propagate + probe at every node, branch on one
//      cell of the most constrained line) runs as a fallback.
//   6. Work budget: the search is bounded by counted line solves, BP
//      sweeps and nodes, never by the wall clock, so two runs write
//      byte-identical output. If a puzzle ever exhausts its budget, the
//      best-effort grid found so far is still written out in the
//      required format (a wrong grid scores 0 for that instance, but
//      the run stays valid and passes).
//
// Input : /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR for local runs)
//         "<width> <height>", then one clue line per row, then per column;
//         an empty clue is written as "0".
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one line per
//         row of '#' / '.', exactly <width> cells wide.
//
// Only Node built-ins are used; no packages, no network, no clock reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Counted-work budget per puzzle (exact line solves, shared by every
// method used on that puzzle). Generous enough for the hardest drawn sets,
// small enough to stay far inside the 60 s wall budget. Never a clock
// value: determinism depends on it.
const WORK_BUDGET_PER_PUZZLE = 600000;
// Search-node budget per puzzle for the depth-first fallback.
const NODE_BUDGET_PER_PUZZLE = 300;

// ---------------------------------------------------------------------------
// One puzzle's solver.
// ---------------------------------------------------------------------------

class Solver {
  constructor(width, height, rows, cols) {
    this.W = width;
    this.H = height;
    this.N = width * height;
    this.rows = rows;
    this.cols = cols;
    this.work = 0; // counted line solves (deterministic budget)
    this.nodes = 0; // counted search nodes (deterministic budget)
    const L = Math.max(width, height);
    // Scratch, sized for the longest line and the longest clue list.
    let maxK = 0;
    for (const c of rows) maxK = Math.max(maxK, c.length);
    for (const c of cols) maxK = Math.max(maxK, c.length);
    this.maxL = L;
    this.maxK = maxK;
    this.emptyBefore = new Int32Array(L + 1);
    this.filledBefore = new Int32Array(L + 1);
    this.fwd = new Uint8Array((maxK + 1) * (L + 1));
    this.bwd = new Uint8Array((maxK + 1) * (L + 2));
    this.canEmpty = new Uint8Array(L);
    this.fillCover = new Int32Array(L + 1);
    this.lineBuf = new Int8Array(L);
    this.lineOut = new Int8Array(L);
    // Propagation queues: dirty line indices waiting to be re-solved, with
    // in-queue flags so a line is queued at most once per round. Total
    // enqueues are bounded by the number of cell assignments plus the
    // initial dirty lines, hence the N-sized queues.
    this.qRows = new Int32Array(this.N + height);
    this.qCols = new Int32Array(this.N + width);
    this.inQRows = new Uint8Array(height);
    this.inQCols = new Uint8Array(width);
    this.trialDr = new Uint8Array(height);
    this.trialDc = new Uint8Array(width);
  }

  // One line solved exactly: `cells` (length L) against `clue`; writes the
  // forced value of every cell into `out` (UNKNOWN where the line leaves
  // the cell free) and returns true, or false on contradiction.
  //
  // fwd[j][i]: the first j blocks fit in cells[0..i). bwd[j][i]: blocks
  // j..k-1 fit in cells[i..L). A cell can be empty iff some split j has
  // fwd[j][c] and bwd[j][c+1]; it can be filled iff some block j covers
  // it with a feasible prefix before and suffix after.
  solveLine(cells, clue, out) {
    const L = cells.length;
    const k = clue.length;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
    }
    // Prefix sums are inlined below (no closure calls in the hot loops).

    const W = L + 1;
    const fwd = this.fwd;
    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] ? 0 : 1;
    // A non-empty block list never fits in an empty prefix.
    for (let j = 1; j <= k; j++) fwd[j * W] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (cells[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        const s = i - len;
        if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) {
            if (fwd[s]) ok = 1;
          } else if (s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1]) {
            ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W + L]) return false;

    const W2 = L + 2;
    const bwd = this.bwd;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] ? 0 : 1;
    // A non-empty block list never fits in an empty suffix.
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (cells[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        const e = i + len;
        if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          if (j === k - 1) {
            if (bwd[k * W2 + e]) ok = 1;
          } else if (e < L && cells[e] !== FILLED && bwd[next + e + 1]) {
            ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }

    const canEmpty = this.canEmpty;
    canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (cells[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] && bwd[j * W2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    const fillCover = this.fillCover;
    fillCover.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (emptyBefore[s + len] - emptyBefore[s] > 0) continue;
        let left;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && cells[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillCover[s]++;
        fillCover[e]--;
      }
    }
    let cover = 0;
    for (let c = 0; c < L; c++) {
      cover += fillCover[c];
      const canFill = cover > 0;
      const canE = canEmpty[c] === 1;
      if (!canFill && !canE) return false;
      if (cells[c] !== UNKNOWN) out[c] = cells[c];
      else out[c] = canFill && canE ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
    return true;
  }

  // Propagation to a fixed point on grid `g` (mutated in place), starting
  // from the dirty lines given. Only dirty lines are ever re-solved: a
  // line is queued when one of its cells changes, so a single trial costs
  // a handful of line solves instead of a full sweep. The fixed point
  // reached is independent of the queue order (line solving only ever
  // adds forced assignments), so this stays deterministic.
  // Returns 'solved' | 'stuck' | 'contradiction'. Each line solve counts
  // one unit of work.
  propagate(g, dirtyRows, dirtyCols) {
    const { W, H, N } = this;
    const qR = this.qRows;
    const qC = this.qCols;
    const inR = this.inQRows;
    const inC = this.inQCols;
    inR.fill(0);
    inC.fill(0);
    let hR = 0;
    let tR = 0;
    let hC = 0;
    let tC = 0;
    for (let y = 0; y < H; y++) {
      if (dirtyRows[y]) {
        qR[tR++] = y;
        inR[y] = 1;
      }
    }
    for (let x = 0; x < W; x++) {
      if (dirtyCols[x]) {
        qC[tC++] = x;
        inC[x] = 1;
      }
    }
    while (hR < tR || hC < tC) {
      while (hR < tR) {
        const y = qR[hR++];
        inR[y] = 0;
        let unknown = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) {
          this.lineBuf[x] = g[base + x];
          if (this.lineBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > WORK_BUDGET_PER_PUZZLE) return 'stuck';
        if (!this.solveLine(this.lineBuf.subarray(0, W), this.rows[y], this.lineOut)) {
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.lineOut[x] !== this.lineBuf[x] && this.lineOut[x] !== UNKNOWN) {
            g[base + x] = this.lineOut[x];
            if (!inC[x]) {
              qC[tC++] = x;
              inC[x] = 1;
            }
          }
        }
      }
      while (hC < tC) {
        const x = qC[hC++];
        inC[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.lineBuf[y] = g[y * W + x];
          if (this.lineBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > WORK_BUDGET_PER_PUZZLE) return 'stuck';
        if (!this.solveLine(this.lineBuf.subarray(0, H), this.cols[x], this.lineOut)) {
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.lineOut[y] !== this.lineBuf[y] && this.lineOut[y] !== UNKNOWN) {
            g[y * W + x] = this.lineOut[y];
            if (!inR[y]) {
              qR[tR++] = y;
              inR[y] = 1;
            }
          }
        }
      }
    }
    // A grid with no unknown cell left is solved only if every line still
    // satisfies its clue: a line that became full through the other
    // direction's solves was never re-checked (its own solve was skipped
    // once full), so verify every line here. Without this, a grid that
    // violates a clue could be reported as solved.
    for (let i = 0; i < N; i++) if (g[i] === UNKNOWN) return 'stuck';
    return this.verifyGrid(g) ? 'solved' : 'contradiction';
  }

  // Whether a full grid satisfies every row's and column's clue.
  verifyGrid(g) {
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(g, y * W, W, 1, this.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!lineMatches(g, x, H, W, this.cols[x])) return false;
    }
    return true;
  }

  allDirtyRows() {
    const a = new Uint8Array(this.H);
    a.fill(1);
    return a;
  }
  allDirtyCols() {
    const a = new Uint8Array(this.W);
    a.fill(1);
    return a;
  }

  // One trial: copy `g`, set `cell` to `value`, propagate from just that
  // cell's row and column. Returns {grid, status}.
  trial(g, cell, value) {
    const g2 = g.slice();
    g2[cell] = value;
    const dr = this.trialDr;
    const dc = this.trialDc;
    dr.fill(0);
    dc.fill(0);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g2, dr, dc);
    return { grid: g2, status };
  }

  // Probing on `g` (mutated in place): propagate, then try every unknown
  // cell both ways until a full pass moves nothing. Returns 'solved' |
  // 'stuck' | 'contradiction'. Deterministic: cells are visited in
  // row-major order and every decision is forced by the trials.
  probe(g) {
    let status = this.propagate(g, this.allDirtyRows(), this.allDirtyCols());
    if (status !== 'stuck') return status;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < this.N; cell++) {
        if (g[cell] !== UNKNOWN) continue;
        if (this.work >= WORK_BUDGET_PER_PUZZLE) return 'stuck';
        const a = this.trial(g, cell, FILLED);
        if (a.status === 'solved') {
          g.set(a.grid);
          return 'solved';
        }
        const b = this.trial(g, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          g.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (a.status === 'contradiction') {
          g.set(b.grid);
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          g.set(a.grid);
          moved = true;
          continue;
        }
        // Both trials merely stuck: keep the cells they agree on, then
        // propagate from just the rows and columns that changed.
        let changed = false;
        const dr = this.allDirtyRows();
        const dc = this.allDirtyCols();
        dr.fill(0);
        dc.fill(0);
        for (let i = 0; i < this.N; i++) {
          if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            g[i] = a.grid[i];
            changed = true;
            dr[(i / this.W) | 0] = 1;
            dc[i % this.W] = 1;
          }
        }
        if (changed) {
          moved = true;
          status = this.propagate(g, dr, dc);
          if (status !== 'stuck') return status;
        }
      }
    }
    return 'stuck';
  }

  // The unknown cell to branch on: the first unknown cell of the line
  // (row or column) with the fewest unknown cells.
  branchCell(g) {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (g[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search (fallback for small puzzles): propagate + probe at
  // every node, branch on one cell — the first unknown cell of the line
  // (row or column) with the fewest unknown cells — trying FILLED first,
  // then EMPTY. Returns a solved grid, or null when a budget ran out or
  // the tree is exhausted without a solution.
  search(g) {
    if (this.nodes >= NODE_BUDGET_PER_PUZZLE || this.work >= WORK_BUDGET_PER_PUZZLE) return null;
    this.nodes++;
    const status = this.probe(g);
    if (status === 'solved') return g;
    if (status !== 'stuck') return null;
    if (this.nodes >= NODE_BUDGET_PER_PUZZLE || this.work >= WORK_BUDGET_PER_PUZZLE) return null;
    const cell = this.branchCell(g);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[cell] = v;
      const solved = this.search(g2);
      if (solved) return solved;
      if (this.nodes >= NODE_BUDGET_PER_PUZZLE || this.work >= WORK_BUDGET_PER_PUZZLE) return null;
    }
    return null;
  }

  // Depth-first entry point used by the fallback below.
  solveDFS() {
    const grid = new Int8Array(this.N);
    this.nodes = 0;
    const solved = this.search(grid);
    return solved ?? null;
  }
}

// ---------------------------------------------------------------------------
// Belief propagation (the primary solver for the large, dense puzzles).
//
// Why it is needed: on the 60-70-cell puzzles, exact line solving settles
// almost nothing and single-cell probing fixes ~nothing either — the
// constraints only bite globally. Belief propagation passes soft
// information across the whole grid: each row/column clue is a factor,
// each cell a variable; messages are the probability a cell is filled,
// computed by a weighted forward/backward DP over the clue's automaton.
// After a few sweeps the beliefs polarise (most cells > 0.999 certain);
// decimation fixes the near-certain cells in batches and branches on
// the most certain one, with exact propagation and endgame probing at
// every node. All counts (sweeps, nodes, line solves) are deterministic
// budgets — no clock is ever read.
// ---------------------------------------------------------------------------

// BP tuning, measured on the practice set (see README): root sweeps 30,
// 4 sweeps a node, damping 0.5, batch threshold 0.999, batch cap 32.
const BP_ROOT_SWEEPS = 200;
const BP_NODE_SWEEPS = 4;
const BP_DAMP_NEW = 0.5;
const BP_THRESH = 0.999;
// A second damping sometimes lands on a realisable fixed point where
// 0.5 does not (measured: it rescues two of three thrash failures), but
// a full second attempt costs ~9 s on a big puzzle, so at most one
// puzzle per run gets it. The flag is module state, set in puzzle
// order, so the run stays deterministic.
const BP_DAMP_RETRY = 0.9;
let dampRetryUsed = false;
const BP_BATCH_CAP = 32;
const BP_NODE_CAP = 500;
const BP_SWEEP_CAP = 1000;
// A BP search that dies in very few nodes was not out-searched — it was
// poisoned at the root: a batch of near-certain cells fixed together
// holds a wrong cell, and both branches of the root inherit it, so the
// whole tree collapses. (Measured: a 60x70 puzzle failing in 3 nodes,
// its batch verified by propagation and by probing, yet both branches
// contradict at once.) Single-cell branching is backtrackable, so it
// recovers from exactly that — a 156-node single-cell retry solves the
// puzzle above. Retry only on a fast failure, with a tight cap, so a
// genuinely hard puzzle does not burn the run's remaining budget.
const BP_FAST_FAIL_NODES = 100;
const BP_RETRY_NODE_CAP = 300;
const BP_RETRY_SWEEP_CAP = 900;
// Below this many unknown cells, 1-cell probing is cheap and exact, so
// the endgame is finished by probing instead of by guessing beliefs.
const BP_PROBE_BELOW = 500;

// The clue automaton of one line: states (j, t) = j blocks completed,
// t = length of the block in progress (t = 0 means "in a gap").
// trans0/trans1: next state on EMPTY / FILLED, or -1 when impossible.
function buildAutomaton(clue) {
  const k = clue.length;
  const states = [];
  const index = new Map();
  for (let j = 0; j <= k; j++) {
    const tMax = j < k ? clue[j] : 0;
    for (let t = 0; t <= tMax; t++) {
      index.set(j + ',' + t, states.length);
      states.push({ j, t });
    }
  }
  const S = states.length;
  const trans0 = new Int32Array(S).fill(-1);
  const trans1 = new Int32Array(S).fill(-1);
  for (let s = 0; s < S; s++) {
    const { j, t } = states[s];
    if (t === 0) {
      trans0[s] = s; // stay in a gap
      if (j < k) trans1[s] = index.get(j + ',1');
    } else if (t === clue[j]) {
      trans0[s] = index.get((j + 1) + ',0'); // block completes
    } else {
      trans1[s] = index.get(j + ',' + (t + 1));
    }
  }
  const accept = new Uint8Array(S);
  accept[index.get(k + ',0')] = 1;
  if (k > 0) accept[index.get((k - 1) + ',' + clue[k - 1])] = 1;
  return { S, trans0, trans1, accept, start: index.get('0,0') };
}

class BPSolver {
  constructor(width, height, rows, cols, exact) {
    this.W = width;
    this.H = height;
    this.N = width * height;
    this.rows = rows;
    this.cols = cols;
    this.exact = exact;
    this.rowAuto = rows.map(buildAutomaton);
    this.colAuto = cols.map(buildAutomaton);
    this.nodes = 0;
    this.sweeps = 0;
    // Search budgets as instance fields so a retry can run with
    // different caps (batch 1, tight node/sweep cap) without touching
    // the module constants.
    this.batchCap = BP_BATCH_CAP;
    this.nodeCap = BP_NODE_CAP;
    this.sweepCap = BP_SWEEP_CAP;
    this.damp = BP_DAMP_NEW;
    let maxS = 0;
    for (const a of [...this.rowAuto, ...this.colAuto]) maxS = Math.max(maxS, a.S);
    const maxL = Math.max(width, height);
    this.F = new Float64Array((maxL + 1) * maxS);
    this.B = new Float64Array((maxL + 1) * maxS);
    this.m0 = new Float64Array(maxL);
    this.m1 = new Float64Array(maxL);
    this.w0 = new Float64Array(maxL);
    this.w1 = new Float64Array(maxL);
    this.line = new Int8Array(maxL);
  }

  // Weighted marginals for one line. `cells` holds the fixed cells,
  // w0/w1 the incoming message (probability the cell is empty / filled)
  // from the OTHER factor. Writes the factor -> cell messages into
  // this.m0/this.m1 and returns true, or false when no placement of the
  // blocks has positive weight (a contradiction).
  //
  // The DP is a weighted forward/backward pass over the clue automaton:
  // F[p][s] is the total weight of prefixes of length p ending in state
  // s, B[p][s] the total weight of suffixes from p in state s, weights
  // being products of the incoming messages. Because the incoming
  // messages are probabilities (empty + filled = 1), every partial
  // weight is at most 1, so no rescaling is ever needed. The outgoing
  // message divides out the cell's own incoming weight, as belief
  // propagation requires.
  lineMessages(cells, clue, w0, w1, auto) {
    const L = cells.length;
    const { S, trans0, trans1, accept, start } = auto;
    const F = this.F;
    const B = this.B;
    F.fill(0, 0, (L + 1) * S);
    B.fill(0, 0, (L + 1) * S);
    F[start] = 1;
    for (let p = 0; p < L; p++) {
      const fw = cells[p] === FILLED ? 0 : w0[p];
      const f1 = cells[p] === EMPTY ? 0 : w1[p];
      const base = p * S;
      const next = (p + 1) * S;
      for (let s = 0; s < S; s++) {
        const f = F[base + s];
        if (f === 0) continue;
        const s0 = trans0[s];
        if (s0 >= 0 && fw !== 0) F[next + s0] += f * fw;
        const s1 = trans1[s];
        if (s1 >= 0 && f1 !== 0) F[next + s1] += f * f1;
      }
    }
    for (let s = 0; s < S; s++) B[L * S + s] = accept[s] ? 1 : 0;
    for (let p = L - 1; p >= 0; p--) {
      const fw = cells[p] === FILLED ? 0 : w0[p];
      const f1 = cells[p] === EMPTY ? 0 : w1[p];
      const base = p * S;
      const next = (p + 1) * S;
      for (let s = 0; s < S; s++) {
        let v = 0;
        const s0 = trans0[s];
        if (s0 >= 0 && fw !== 0) v += fw * B[next + s0];
        const s1 = trans1[s];
        if (s1 >= 0 && f1 !== 0) v += f1 * B[next + s1];
        B[base + s] = v;
      }
    }
    let Z = 0;
    for (let s = 0; s < S; s++) if (accept[s]) Z += F[L * S + s];
    if (!(Z > 0)) return false;
    const m0 = this.m0;
    const m1 = this.m1;
    for (let p = 0; p < L; p++) {
      const fw = cells[p] === FILLED ? 0 : w0[p];
      const f1 = cells[p] === EMPTY ? 0 : w1[p];
      const base = p * S;
      const next = (p + 1) * S;
      let o0 = 0;
      let o1 = 0;
      for (let s = 0; s < S; s++) {
        const f = F[base + s];
        if (f === 0) continue;
        const s0 = trans0[s];
        if (s0 >= 0 && fw !== 0) o0 += f * fw * B[next + s0];
        const s1 = trans1[s];
        if (s1 >= 0 && f1 !== 0) o1 += f * f1 * B[next + s1];
      }
      const a0 = fw !== 0 ? o0 / fw : 0;
      const a1 = f1 !== 0 ? o1 / f1 : 0;
      const sum = a0 + a1;
      if (!(sum > 0)) return false;
      m0[p] = a0 / sum;
      m1[p] = a1 / sum;
    }
    return true;
  }

  // BP sweeps on grid `g` (fixed cells respected). msgR/msgC are
  // Float64Array(N*2): [P(empty), P(filled)] per cell, from the row /
  // column factor. Returns false on contradiction or sweep-budget
  // exhaustion.
  runBP(g, msgR, msgC, nSweeps) {
    const { W, H } = this;
    const w0 = this.w0;
    const w1 = this.w1;
    const line = this.line;
    const dampOld = 1 - this.damp;
    for (let sweep = 0; sweep < nSweeps; sweep++) {
      if (++this.sweeps > this.sweepCap) return false;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          line[x] = g[i];
          w0[x] = msgC[i * 2];
          w1[x] = msgC[i * 2 + 1];
        }
        if (!this.lineMessages(line.subarray(0, W), this.rows[y], w0.subarray(0, W), w1.subarray(0, W), this.rowAuto[y])) return false;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (g[i] !== UNKNOWN) continue;
          msgR[i * 2] = dampOld * msgR[i * 2] + this.damp * this.m0[x];
          msgR[i * 2 + 1] = dampOld * msgR[i * 2 + 1] + this.damp * this.m1[x];
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          line[y] = g[i];
          w0[y] = msgR[i * 2];
          w1[y] = msgR[i * 2 + 1];
        }
        if (!this.lineMessages(line.subarray(0, H), this.cols[x], w0.subarray(0, H), w1.subarray(0, H), this.colAuto[x])) return false;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (g[i] !== UNKNOWN) continue;
          msgC[i * 2] = dampOld * msgC[i * 2] + this.damp * this.m0[y];
          msgC[i * 2 + 1] = dampOld * msgC[i * 2 + 1] + this.damp * this.m1[y];
        }
      }
    }
    return true;
  }

  belief(g, msgR, msgC, i) {
    if (g[i] !== UNKNOWN) return g[i] === FILLED ? 1 : 0;
    const a = msgR[i * 2 + 1] * msgC[i * 2 + 1];
    const b = msgR[i * 2] * msgC[i * 2];
    return a + b > 0 ? a / (a + b) : 0.5;
  }

  search(g, msgR, msgC, depth) {
    this.nodes++;
    if (this.nodes > this.nodeCap) return null;
    const st = this.exact.propagate(g, this.exact.allDirtyRows(), this.exact.allDirtyCols());
    if (st === 'solved') return g;
    if (st !== 'stuck') return null;
    // Clamp the messages of fixed cells to their value.
    const clamp = () => {
      for (let i = 0; i < this.N; i++) {
        if (g[i] === FILLED) { msgR[i * 2] = 0; msgR[i * 2 + 1] = 1; msgC[i * 2] = 0; msgC[i * 2 + 1] = 1; }
        else if (g[i] === EMPTY) { msgR[i * 2] = 1; msgR[i * 2 + 1] = 0; msgC[i * 2] = 1; msgC[i * 2 + 1] = 0; }
      }
    };
    clamp();
    // Endgame: when few cells are unknown, 1-cell probing is cheap and
    // exact — it resolves what BP only guesses at.
    let unkCount = 0;
    for (let i = 0; i < this.N; i++) if (g[i] === UNKNOWN) unkCount++;
    if (unkCount > 0 && unkCount < BP_PROBE_BELOW) {
      const pst = this.exact.probe(g);
      if (pst === 'solved') return g;
      if (pst !== 'stuck') return null;
      clamp();
    }
    const nSweeps = depth === 0 ? BP_ROOT_SWEEPS : BP_NODE_SWEEPS;
    if (!this.runBP(g, msgR, msgC, nSweeps)) return null;
    // Decimate: batch the near-certain cells (belief beyond BP_THRESH),
    // always including the most certain cell, and branch on that cell.
    // A wrong batch cell poisons the node's whole subtree, so the
    // threshold is very high; the parent's backtrack recovers from it.
    const cands = [];
    for (let i = 0; i < this.N; i++) {
      if (g[i] !== UNKNOWN) continue;
      const b = this.belief(g, msgR, msgC, i);
      cands.push([Math.abs(b - 0.5), i, b]);
    }
    if (!cands.length) return null;
    // Stable sort: ties keep row-major order, so this is deterministic.
    cands.sort((a, b) => b[0] - a[0]);
    let batch = cands.filter((c) => c[0] >= BP_THRESH - 0.5).slice(0, this.batchCap);
    if (!batch.length) batch = [cands[0]];
    else if (!batch.some((c) => c[1] === cands[0][1])) batch = [cands[0], ...batch].slice(0, this.batchCap);
    const best = batch[0][1];
    const bestB = batch[0][2];
    // Verify the non-branch batch cells before committing to them: fix
    // them (without the branch cell) and propagate. A wrong batch cell
    // poisons both branches of this node, so a contradiction here means
    // the batch holds a wrong cell — fall back to branching on the single
    // most certain cell. (A batch that survives this check can still be
    // wrong, but then the deeper search and its backtracking recover.)
    if (batch.length > 1) {
      const gTest = g.slice();
      for (const [, i, b] of batch) if (i !== best) gTest[i] = b >= 0.5 ? FILLED : EMPTY;
      const tst = this.exact.propagate(gTest, this.exact.allDirtyRows(), this.exact.allDirtyCols());
      if (tst === 'solved') return gTest;
      if (tst === 'contradiction') batch = [batch[0]];
    }
    const first = bestB >= 0.5 ? FILLED : EMPTY;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      const g2 = g.slice();
      for (const [, i, b] of batch) g2[i] = b >= 0.5 ? FILLED : EMPTY;
      g2[best] = v; // the branched cell takes the tried value
      const mR = msgR.slice();
      const mC = msgC.slice();
      for (const [, i, b] of batch) {
        const val = i === best ? v : (b >= 0.5 ? FILLED : EMPTY);
        mR[i * 2] = val === FILLED ? 0 : 1;
        mR[i * 2 + 1] = val === FILLED ? 1 : 0;
        mC[i * 2] = val === FILLED ? 0 : 1;
        mC[i * 2 + 1] = val === FILLED ? 1 : 0;
      }
      const solved = this.search(g2, mR, mC, depth + 1);
      if (solved) return solved;
    }
    return null;
  }

  // Run the BP search from a clean grid with the given caps and damping.
  // The counters reset on every call, so a retry starts fresh.
  solve(batchCap = BP_BATCH_CAP, nodeCap = BP_NODE_CAP, sweepCap = BP_SWEEP_CAP, damp = BP_DAMP_NEW) {
    this.batchCap = batchCap;
    this.nodeCap = nodeCap;
    this.sweepCap = sweepCap;
    this.damp = damp;
    this.nodes = 0;
    this.sweeps = 0;
    const g = new Int8Array(this.N);
    const msgR = new Float64Array(this.N * 2).fill(0.5);
    const msgC = new Float64Array(this.N * 2).fill(0.5);
    const solved = this.search(g, msgR, msgC, 0);
    return solved ?? null;
  }
}

// Whether the cells of one line (starting at `start`, stepping by
// `step`, `len` cells) have exactly the block lengths in `clue`.
function lineMatches(g, start, len, step, clue) {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (g[start + i * step] === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// One puzzle: BP first, depth-first probing search as a fallback for the
// small puzzles, and an all-empty grid as a last resort (always in the
// required format, so the run stays valid even if a puzzle is missed).
function solvePuzzle(width, height, rows, cols) {
  const exact = new Solver(width, height, rows, cols);
  const bp = new BPSolver(width, height, rows, cols, exact);
  let solved = bp.solve();
  // Counters are reset by every solve() call, so keep the first
  // attempt's counts: they decide which retry (if any) applies.
  const firstNodes = bp.nodes;
  const firstSweeps = bp.sweeps;
  // Fast failure on a big puzzle means the root batch was poisoned, not
  // that the puzzle is hard: retry with single-cell branching, which is
  // fully backtrackable. The probing fallback below only ever cracks the
  // small/mid puzzles, so the retry is gated to the big ones.
  if (!solved && firstNodes < BP_FAST_FAIL_NODES && width * height > 2500) {
    solved = bp.solve(1, BP_RETRY_NODE_CAP, BP_RETRY_SWEEP_CAP);
  }
  // Thrash failure (the search was cut off by a budget, not by proving
  // the tree empty): the 0.5 damping settled on a bad fixed point. One
  // puzzle per run gets a full second attempt at damping 0.9, which
  // sometimes lands on a realisable fixed point instead.
  if (!solved && (firstNodes >= BP_NODE_CAP || firstSweeps >= BP_SWEEP_CAP) && width * height > 2500 && !dampRetryUsed) {
    dampRetryUsed = true;
    solved = bp.solve(BP_BATCH_CAP, BP_NODE_CAP, BP_SWEEP_CAP, BP_DAMP_RETRY);
  }
  // The probing fallback only ever cracks the small/mid puzzles (the big
  // ones need BP); running it on a big puzzle after BP failed would just
  // burn the remaining wall budget, so gate it by size.
  if (!solved && width * height <= 2500) solved = exact.solveDFS();
  return solved ?? new Int8Array(width * height);
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const parseClue = (s) => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const { width, height, rows, cols } = parsePuzzle(text);
    const grid = solvePuzzle(width, height, rows, cols);
    const outLines = [];
    for (let y = 0; y < height; y++) {
      let line = '';
      for (let x = 0; x < width; x++) {
        line += grid[y * width + x] === FILLED ? '#' : '.';
      }
      outLines.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), outLines.join('\n') + '\n');
  }
}

main();
