// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
// One program, one run: answers a whole set of 10 puzzles (i001..i010) in
// /input/<id>/puzzle.txt, writing /output/<id>/solution.txt for each.
//
// Method (all deterministic: no randomness, no wall-clock decisions in the
// search, so two runs write byte-identical output):
//   1. Exact line solving by forward/backward DP over block placements.
//      The DP counts placements (capped), so each solve also yields, per
//      cell, how many valid placements fill it, and per line its total
//      number of placements.
//   2. Constraint propagation to a fixed point over dirty rows/columns.
//   3. Probing at the root (work-capped): every unknown cell tried both
//      ways; a value that contradicts is ruled out, and cells both trials
//      agree on are set.
//   4. Depth-first backtracking search, propagating at every node.
//      Branching is on a whole line: the line with the fewest placements
//      is enumerated and each placement tried in turn (one placement fixes
//      an entire line, so propagation prunes hard). When even the most
//      constrained line has too many placements, fall back to branching on
//      a single cell of that line. A work budget (counted in line solves)
//      bounds the search; an unsolved puzzle still gets a valid-format
//      best-effort grid.
//
// Usage (as the harness runs it):
//   node main.ts            (reads /input, writes /output)
//   MAKEFUN_INPUT_DIR=... MAKEFUN_OUTPUT_DIR=... node main.ts
//   DEBUG_NONO=1 node main.ts   (per-phase timings on stderr)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const CAP = 1e9; // placement counts are capped; only >0 / ratios matter.
const DEBUG = process.env.DEBUG_NONO === '1';
const dbg = (...a: unknown[]): void => {
  if (DEBUG) console.error('[nono]', ...a);
};

type Clue = number[];
interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function lineClue(cells: Int8Array | number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

function sameClue(cells: Int8Array, clue: number[]): boolean {
  const got = lineClue(cells);
  return got.length === clue.length && got.every((v, i) => v === clue[i]);
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/** Solver state for one puzzle; scratch buffers are reused across calls. */
export class Solver {
  p: Puzzle;
  work = 0; // line solves spent
  budget: number;
  probeCap: number;
  wallDeadline: number; // safety net only; budgets are sized so it never fires
  nodes = 0;
  // scratch, sized for the longest line / most blocks of this puzzle
  fwd: Float64Array;
  bwd: Float64Array;
  fillCount: Float64Array;
  emptyCount: Float64Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  rowTotals: Float64Array;
  colTotals: Float64Array;
  lineBuf: Int8Array;
  lineOut: Int8Array;
  lineFill: Float64Array;

  constructor(p: Puzzle, budget: number, probeCap: number, wallDeadline: number) {
    this.p = p;
    this.budget = budget;
    this.probeCap = probeCap;
    this.wallDeadline = wallDeadline;
    const L = Math.max(p.width, p.height);
    const maxBlocks = Math.max(
      ...p.rows.map((c) => c.length),
      ...p.cols.map((c) => c.length),
    );
    const n = (maxBlocks + 1) * (L + 2) + 8;
    this.fwd = new Float64Array(n);
    this.bwd = new Float64Array(n);
    this.fillCount = new Float64Array(L);
    this.emptyCount = new Float64Array(L);
    this.emptyBefore = new Int32Array(L + 1);
    this.filledBefore = new Int32Array(L + 1);
    this.rowTotals = new Float64Array(p.height).fill(Infinity);
    this.colTotals = new Float64Array(p.width).fill(Infinity);
    this.lineBuf = new Int8Array(L);
    this.lineOut = new Int8Array(L);
    this.lineFill = new Float64Array(L);
  }

  get outOfWork(): boolean {
    return this.work >= this.budget;
  }

  /**
   * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells.
   * Writes forced cells into `out` (UNKNOWN where undecided), the per-cell
   * fill-placement counts into `fill` (when given), and returns the total
   * number of valid placements, or 0 on contradiction. Leaves the DP
   * tables (fwd/bwd) and prefix counts in scratch for the caller.
   */
  solveLine(line: Int8Array, clue: Clue, out: Int8Array, fill: Float64Array | null): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    }

    for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
    // Boundary entries the recurrence reads but never writes (a fresh
    // array would hold 0 there); the scratch is reused, so clear them.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      for (let i = 1; i <= L; i++) {
        // The two cases are disjoint (cell i-1 empty vs filled by the
        // block ending here), so their counts ADD; a boolean OR would do
        // for existence, but counts need the sum.
        let v = fwd[j * W1 + i - 1]! !== 0 && line[i - 1] !== FILLED ? fwd[j * W1 + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
          let w = 0;
          if (j === 1) w = fwd[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) w = fwd[(j - 1) * W1 + s - 1]!;
          v += w;
        }
        fwd[j * W1 + i] = v > CAP ? CAP : v;
      }
    }
    const total = fwd[k * W1 + L]!;
    if (total === 0) return 0;

    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L]! - filledBefore[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // same boundary rule
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      for (let i = L - 1; i >= 0; i--) {
        // Same disjoint-cases-add rule as the forward pass.
        let v = line[i] !== FILLED && bwd[j * W2 + i + 1]! !== 0 ? bwd[j * W2 + i + 1]! : 0;
        const e = i + len;
        if (e <= L && emptyBefore[e]! - emptyBefore[i]! === 0) {
          let w = 0;
          if (j === k - 1) w = bwd[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) w = bwd[(j + 1) * W2 + e + 1]!;
          v += w;
        }
        bwd[j * W2 + i] = v > CAP ? CAP : v;
      }
    }

    if (fill) {
      fill.fill(0, 0, L);
      this.emptyCount.fill(0, 0, L);
      for (let c = 0; c < L; c++) {
        if (line[c] === FILLED) continue;
        let e = 0;
        for (let j = 0; j <= k; j++) {
          const a = fwd[j * W1 + c]!;
          if (a !== 0) {
            const b = bwd[j * W2 + c + 1]!;
            if (b !== 0) e += a * b;
          }
        }
        this.emptyCount[c] = e > CAP ? CAP : e;
      }
      for (let j = 0; j < k; j++) {
        const len = clue[j]!;
        for (let s = 0; s + len <= L; s++) {
          if (emptyBefore[s + len]! - emptyBefore[s]! !== 0) continue;
          let left: number;
          if (j === 0) left = fwd[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) left = fwd[j * W1 + s - 1]!;
          else continue;
          if (left === 0) continue;
          const e = s + len;
          let right: number;
          if (j === k - 1) right = bwd[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) right = bwd[(j + 1) * W2 + e + 1]!;
          else continue;
          if (right === 0) continue;
          const w = left * right > CAP ? CAP : left * right;
          for (let c = s; c < e; c++) {
            const nv = fill[c]! + w;
            fill[c] = nv > CAP ? CAP : nv;
          }
        }
      }
    }

    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      const f = fill ? fill[c]! > 0 : false;
      const e = fill ? this.emptyCount[c]! > 0 : true;
      if (fill) {
        if (!f && !e) return 0;
        out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
      } else {
        out[c] = UNKNOWN;
      }
    }
    return total;
  }

  /**
   * Propagate to a fixed point. Only dirty lines are re-solved.
   * Returns 'solved' | 'stuck' | 'contradiction' | 'out' (work budget spent).
   */
  propagate(
    grid: Int8Array,
    dirtyRows: Uint8Array | null,
    dirtyCols: Uint8Array | null,
  ): string {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    const lineBuf = this.lineBuf;
    const lineOut = this.lineOut;
    const lineFill = this.lineFill;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          lineBuf[x] = grid[y * W + x]!;
          if (lineBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          // A full line is never re-solved, so check its clue now: a
          // branch can fill a line inconsistently, and the contradiction
          // must surface here, not only when the whole grid fills.
          if (!sameClue(lineBuf.subarray(0, W), rows[y]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'out';
        const sub = lineBuf.subarray(0, W);
        const outSub = lineOut.subarray(0, W);
        const fillSub = lineFill.subarray(0, W);
        const total = this.solveLine(sub, rows[y]!, outSub, fillSub);
        if (total === 0) return 'contradiction';
        this.rowTotals[y] = total;
        for (let x = 0; x < W; x++) {
          if (outSub[x] !== sub[x]) {
            grid[y * W + x] = outSub[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          lineBuf[y] = grid[y * W + x]!;
          if (lineBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!sameClue(lineBuf.subarray(0, H), cols[x]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.budget) return 'out';
        const sub = lineBuf.subarray(0, H);
        const outSub = lineOut.subarray(0, H);
        const fillSub = lineFill.subarray(0, H);
        const total = this.solveLine(sub, cols[x]!, outSub, fillSub);
        if (total === 0) return 'contradiction';
        this.colTotals[x] = total;
        for (let y = 0; y < H; y++) {
          if (outSub[y] !== sub[y]) {
            grid[y * W + x] = outSub[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  /** Trial: set one cell, propagate on a copy, return status + grid. */
  trial(grid: Int8Array, cell: number, value: number): { status: string; grid: Int8Array } {
    const g = grid.slice();
    g[cell] = value;
    const { width: W, height: H } = this.p;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    const status = this.propagate(g, dr, dc);
    return { status, grid: g };
  }

  /**
   * Full probing on a stuck grid (work-capped by this.probeCap):
   * every unknown cell tried both ways; a contradicting value is ruled
   * out (the surviving trial's deductions are adopted wholesale); cells
   * both trials agree on are set. Returns 'solved' | 'stuck' |
   * 'contradiction' | 'out' | 'cap' (probe cap reached, grid kept as is).
   */
  probe(grid: Int8Array): string {
    const startWork = this.work;
    let r = this.propagate(grid, null, null);
    if (r !== 'stuck') return r;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.outOfWork) return 'out';
        if (this.work - startWork > this.probeCap) return 'cap';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'out') return 'out';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (b.status === 'out') return 'out';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            r = this.propagate(grid, null, null);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /**
   * Probing restricted to one line's unknown cells (work-capped): each
   * cell tried both ways; a contradicting value is ruled out and the
   * surviving trial's deductions adopted; cells both trials agree on are
   * set. Cheaper than full probing and aimed at the most constrained
   * line. Returns 'solved' | 'stuck' | 'contradiction' | 'out' | 'cap'.
   * The grid is left at a propagation fixed point.
   */
  probeLine(grid: Int8Array, isRow: boolean, idx: number, workCap: number): string {
    const startWork = this.work;
    const { width: W, height: H } = this.p;
    const cells: number[] = [];
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[idx * W + x] === UNKNOWN) cells.push(idx * W + x);
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + idx] === UNKNOWN) cells.push(y * W + idx);
    }
    for (let moved = true; moved; ) {
      moved = false;
      for (const cell of cells) {
        if (this.outOfWork) return 'out';
        if (this.work - startWork > workCap) return 'cap';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'out') return 'out';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (b.status === 'out') return 'out';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            const r = this.propagate(grid, null, null);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /** The most constrained line with unknowns: {isRow, idx, total, unknowns}. */
  chooseBranch(grid: Int8Array): { isRow: boolean; idx: number; total: number; unknowns: number } {
    const { width: W, height: H } = this.p;
    let best = { isRow: true, idx: -1, total: Infinity, unknowns: Infinity };
    const score = (total: number, unknowns: number): number =>
      total >= CAP ? 1e15 + unknowns : total;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n === 0) continue;
      const t = this.rowTotals[y]!;
      if (score(t, n) < score(best.total, best.unknowns)) {
        best = { isRow: true, idx: y, total: t, unknowns: n };
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n === 0) continue;
      const t = this.colTotals[x]!;
      if (score(t, n) < score(best.total, best.unknowns)) {
        best = { isRow: false, idx: x, total: t, unknowns: n };
      }
    }
    return best;
  }

  /**
   * Enumerate every valid placement of one line (row or column) as full
   * line patterns. Returns null when there are more than `cap`
   * placements (caller falls back to cell branching) or on contradiction.
   * Uses the DP tables solveLine leaves in scratch.
   */
  linePlacements(grid: Int8Array, isRow: boolean, idx: number, cap: number): Int8Array[] | null {
    const { width: W, height: H } = this.p;
    const L = isRow ? W : H;
    const clue = isRow ? this.p.rows[idx]! : this.p.cols[idx]!;
    const line = new Int8Array(L);
    if (isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[idx * W + x]!;
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + idx]!;
    }
    const out = new Int8Array(L);
    // No fill counts needed here: only the DP tables (fwd/bwd) matter.
    const total = this.solveLine(line, clue, out, null);
    if (total === 0) return null;
    if (total > cap) return null;
    const k = clue.length;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyBefore = this.emptyBefore;
    const W1 = L + 1;
    const W2 = L + 2;
    const out_patterns: Int8Array[] = [];
    const starts: number[] = [];
    const rec = (j: number, minStart: number): boolean => {
      if (out_patterns.length > cap) return false;
      if (j === k) {
        // Tail must hold no filled cell (minStart may be L+1 when the
        // last block ends exactly at the line's end: then no tail exists).
        if (minStart < L && this.filledBefore[L]! - this.filledBefore[minStart]! !== 0) return true;
        const pat = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          const s = starts[b]!;
          for (let c = s; c < s + clue[b]!; c++) pat[c] = FILLED;
        }
        out_patterns.push(pat);
        return true;
      }
      const len = clue[j]!;
      for (let s = minStart; s + len <= L; s++) {
        if (emptyBefore[s + len]! - emptyBefore[s]! !== 0) continue;
        // No filled cell may sit uncovered in the gap before this block.
        if (this.filledBefore[s]! - this.filledBefore[minStart]! !== 0) continue;
        let leftOk: boolean;
        if (j === 0) leftOk = fwd[s]! > 0;
        else leftOk = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1]! > 0;
        if (!leftOk) continue;
        const e = s + len;
        let rightOk: boolean;
        if (j === k - 1) rightOk = bwd[k * W2 + e]! > 0;
        else rightOk = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1]! > 0;
        if (!rightOk) continue;
        starts[j] = s;
        if (!rec(j + 1, e + 1)) return false;
      }
      return true;
    };
    rec(0, 0);
    if (out_patterns.length > cap) return null;
    return out_patterns;
  }

  /** Depth-first search with propagation at every node. Dirty line sets
   *  make each node's propagation incremental: only lines the branch
   *  touched (and what they cascade into) are re-solved. */
  dfs(
    grid: Int8Array,
    depth: number,
    dirtyRows: Uint8Array | null,
    dirtyCols: Uint8Array | null,
  ): Int8Array | null {
    this.nodes++;
    const status = this.propagate(grid, dirtyRows, dirtyCols);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    if (this.outOfWork || Date.now() > this.wallDeadline) return null;
    let branch = this.chooseBranch(grid);
    if (branch.idx < 0) return null;
    if (depth === 0) dbg(`root branch ${branch.isRow ? 'row' : 'col'} ${branch.idx} total=${branch.total} unknowns=${branch.unknowns}`);
    // At shallow depths, probe the most constrained line before branching:
    // after a few cells are fixed, single-cell probes start forcing cells.
    if (depth >= 1 && depth <= 3) {
      const pr = this.probeLine(grid, branch.isRow, branch.idx, 4000);
      if (pr === 'solved') return grid;
      if (pr === 'contradiction' || pr === 'out') return null;
      if (pr === 'stuck' || pr === 'cap') {
        branch = this.chooseBranch(grid);
        if (branch.idx < 0) return null;
      }
    }
    const { width: W, height: H } = this.p;
    // Try whole-line branching first when the line has few placements.
    if (branch.total <= 1000) {
      const placements = this.linePlacements(grid, branch.isRow, branch.idx, 1000);
      if (placements && placements.length > 1) {
        for (const pat of placements) {
          const g = grid.slice();
          let dr: Uint8Array;
          let dc: Uint8Array;
          if (branch.isRow) {
            for (let x = 0; x < W; x++) g[branch.idx * W + x] = pat[x]!;
            dr = new Uint8Array(H);
            dc = new Uint8Array(W).fill(1);
          } else {
            for (let y = 0; y < H; y++) g[y * W + branch.idx] = pat[y]!;
            dr = new Uint8Array(H).fill(1);
            dc = new Uint8Array(W);
          }
          const r = this.dfs(g, depth + 1, dr, dc);
          if (r) return r;
          if (this.outOfWork || Date.now() > this.wallDeadline) return null;
        }
        return null;
      }
    }
    // Fallback: branch on the most informative unknown cell of the chosen
    // line — the one whose fill probability is closest to 1/2 — trying
    // the likelier value first. (A near-forced cell barely splits the
    // search; a coin-flip cell does.)
    const lineLen = branch.isRow ? W : H;
    const clue = branch.isRow ? this.p.rows[branch.idx]! : this.p.cols[branch.idx]!;
    const line = new Int8Array(lineLen);
    if (branch.isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[branch.idx * W + x]!;
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + branch.idx]!;
    }
    const out = new Int8Array(lineLen);
    const fill = new Float64Array(lineLen);
    this.work++;
    const total = this.solveLine(line, clue, out, fill);
    if (total === 0) return null;
    let cell = -1;
    let firstVal = FILLED;
    let bestScore = Infinity;
    for (let c = 0; c < lineLen; c++) {
      if (line[c] !== UNKNOWN) continue;
      const pFill = fill[c]! / total;
      const score = Math.abs(pFill - 0.5);
      if (score < bestScore) {
        bestScore = score;
        cell = branch.isRow ? branch.idx * W + c : c * W + branch.idx;
        firstVal = pFill >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (cell < 0) return null;
    const secondVal = firstVal === FILLED ? EMPTY : FILLED;
    for (const v of [firstVal, secondVal]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[((cell / W) | 0)] = 1;
      dc[cell % W] = 1;
      const r = this.dfs(g, depth + 1, dr, dc);
      if (r) return r;
      if (this.outOfWork || Date.now() > this.wallDeadline) return null;
    }
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.p.width * this.p.height);
    const t0 = Date.now();
    const r = this.probe(grid);
    dbg(`probe ${r} work=${this.work} unknown=${countUnknown(grid)} ${Date.now() - t0}ms`);
    if (r === 'solved') return grid;
    if ((r === 'stuck' || r === 'cap') && !this.outOfWork) {
      const found = this.dfs(grid, 0, null, null);
      dbg(`dfs ${found ? 'solved' : 'failed'} work=${this.work} nodes=${this.nodes} ${Date.now() - t0}ms`);
      if (found) return found;
    }
    return grid; // best effort: unknowns stay 0, written as '.'
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const start = Date.now();
  // Safety net only: the work budgets below are sized so the whole set
  // finishes far inside the 60 s wall budget; this deadline must never
  // decide an answer (wall-clock decisions would break determinism).
  const wallDeadline = start + Number(process.env.NONO_WALL_MS ?? 52_000);
  // Global work cap for the whole set (counted in line solves): bounds
  // the run's wall time deterministically on any machine. Small and
  // medium puzzles solve far below their caps, so the big ones get most
  // of it; if it runs out, the rest get best-effort empty grids.
  const GLOBAL_WORK_CAP = 600_000;
  let usedWork = 0;
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const cells = p.width * p.height;
    // Work budget scales with size; probing a 65x69 grid is the dear part.
    const perPuzzleCap = cells <= 900 ? 150_000 : cells <= 2500 ? 400_000 : 200_000;
    const probeCap = cells <= 900 ? 50_000 : cells <= 2500 ? 150_000 : 300_000;
    // Env overrides for experiments (not used by the harness run).
    const envBudget = Number(process.env.NONO_BUDGET ?? 0);
    const envProbe = Number(process.env.NONO_PROBE_CAP ?? 0);
    const cap = envBudget > 0 ? envBudget : Math.min(perPuzzleCap, remaining);
    const remaining = GLOBAL_WORK_CAP - usedWork;
    let grid: Int8Array;
    if (remaining <= 0 && envBudget <= 0) {
      grid = new Int8Array(cells); // best effort: all empty
    } else {
      const solver = new Solver(p, cap, envProbe > 0 ? envProbe : probeCap, wallDeadline);
      const t0 = Date.now();
      grid = solver.solve();
      usedWork += solver.work;
      dbg(`${id} ${p.width}x${p.height} solved=${verify(p, grid)} work=${solver.work} ${Date.now() - t0}ms`);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
  dbg(`total work=${usedWork} wall=${Date.now() - start}ms`);
}

if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) main();
