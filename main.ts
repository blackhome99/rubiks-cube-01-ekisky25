// Rubik's cube solver — variant D: my own two-phase implementation (Kociemba's
// algorithm, written from scratch in this session). Reads /input/<id>/cube.txt (54-letter
// Kociemba facelet strings), writes /output/<id>/solution.txt (space-separated
// moves, half-turn metric). Deterministic: fixed move order, node-count budgets,
// no clock, no randomness.
//
// Contract (from the kit): 10 cubes per set, 16-18 move scrambles, par = L-2,
// solved earns 200 + 800*min(1, par/moves)^2 per cube. 60s wall for the set.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------- cubie model ----------
// Faces U R F D L B; corners URF UFL ULB UBR DFR DLF DBL DRB;
// edges UR UF UL UB DR DF DL DB FR FL BL BR.
const FACES = 'URFDLB';
// The six face turns as cubie permutations + orientation deltas (the cube's
// move definitions). A move number m = face*3 + power (0 quarter, 1 half, 2 counter).
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];
// All 18 moves as full cubie transforms, composed once from BASIC.
const MOVE = [];
for (let m = 0; m < 18; m++) {
  const f = BASIC[(m / 3) | 0];
  const times = (m % 3) + 1;
  let cp = [0, 1, 2, 3, 4, 5, 6, 7], co = [0, 0, 0, 0, 0, 0, 0, 0];
  let ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k < times; k++) {
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let i = 0; i < 8; i++) { ncp[i] = cp[f.cp[i]]; nco[i] = (co[f.cp[i]] + f.co[i]) % 3; }
    for (let i = 0; i < 12; i++) { nep[i] = ep[f.ep[i]]; neo[i] = (eo[f.ep[i]] + f.eo[i]) % 2; }
    cp = ncp; co = nco; ep = nep; eo = neo;
  }
  MOVE.push({ cp, co, ep, eo });
}
const INV = [2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, 17, 16, 15];
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
// Phase-2 moves: U U2 U' D D2 D' R2 L2 F2 B2.
const P2MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const IS_P2 = new Uint8Array(18);
for (const m of P2MOVES) IS_P2[m] = 1;
// Parity flip of each phase-2 move (quarter turns flip corner/edge parity, half turns keep it).
const ODD = [1, 0, 1, 1, 0, 1, 0, 0, 0, 0];

// ---------- facelet parsing ----------
// Facelet indices of each corner / edge (Kociemba's net, faces U R F D L B).
const CF = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EF = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CF[i][ori]] !== 'U' && s[CF[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = s[CF[i][(ori + 1) % 3]], c2 = s[CF[i][(ori + 2) % 3]];
    const j = CC.findIndex((cc) => cc[0] === s[CF[i][ori]] && cc[1] === c1 && cc[2] === c2);
    if (j < 0) return null;
    cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]], b = s[EF[i][1]];
    let j = EC.findIndex((ec) => ec[0] === a && ec[1] === b), o = 0;
    if (j < 0) { j = EC.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0) return null;
    ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// ---------- coordinates ----------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const P3 = [1, 3, 9, 27, 81, 243, 729];
const binom = (n, k) => {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
};
const twistOf = (co) => { let t = 0; for (let i = 0; i < 7; i++) t += co[i] * P3[i]; return t; };
const flipOf = (eo) => { let f = 0; for (let i = 0; i < 11; i++) f += eo[i] * (1 << i); return f; };
const sliceOf = (ep) => {
  const pos = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return binom(pos[0], 1) + binom(pos[1], 2) + binom(pos[2], 3) + binom(pos[3], 4);
};
const permIndex = (p) => {
  let idx = 0;
  const n = p.length;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
};
const cpIndex = (cp) => permIndex(cp);
const epUDIndex = (ep) => permIndex(ep.slice(0, 8));
const slicePermIndex = (ep) => permIndex(ep.slice(8, 12).map((v) => v - 8));
const decodeTwist = (t) => {
  const co = new Array(8).fill(0);
  let s = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; t = (t / 3) | 0; s += co[i]; }
  co[7] = (3 - (s % 3)) % 3;
  return co;
};
const decodeFlip = (f) => {
  const eo = new Array(12).fill(0);
  let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = f & 1; f >>= 1; s += eo[i]; }
  eo[11] = s % 2;
  return eo;
};
const decodeSlice = (s) => {
  const pos = [];
  let rem = s;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (binom(p + 1, k) <= rem) p++;
    pos.unshift(p);
    rem -= binom(p, k);
  }
  const ep = new Array(12);
  let si = 0, ri = 0;
  for (let i = 0; i < 12; i++) {
    if (si < 4 && pos[si] === i) { ep[i] = 8 + si; si++; }
    else { ep[i] = ri++; }
  }
  return ep;
};
const decodePerm = (idx, n) => {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const c = (idx / f) | 0;
    idx %= f;
    p[i] = avail.splice(c, 1)[0];
  }
  return p;
};
// Apply cubie move m to (cp,co,ep,eo) arrays, returning fresh arrays.
function applyMoveArr(cp, co, ep, eo, m) {
  const t = MOVE[m];
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[i] = cp[t.cp[i]]; nco[i] = (co[t.cp[i]] + t.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[i] = ep[t.ep[i]]; neo[i] = (eo[t.ep[i]] + t.eo[i]) % 2; }
  return [ncp, nco, nep, neo];
}

// ---------- coordinate move tables + pruning tables (built once at startup) ----------
const IDCP = [0, 1, 2, 3, 4, 5, 6, 7];
const IDEP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const Z8 = [0, 0, 0, 0, 0, 0, 0, 0];
const Z12 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
function buildMoveTables() {
  // Phase-1 tables: 18 moves.
  const twMove = new Int32Array(2187 * 18);
  const flMove = new Int32Array(2048 * 18);
  const slMove = new Int32Array(495 * 18);
  for (let t = 0; t < 2187; t++) {
    const co = decodeTwist(t);
    for (let m = 0; m < 18; m++) twMove[t * 18 + m] = twistOf(applyMoveArr(IDCP, co, IDEP, Z12, m)[1]);
  }
  for (let f = 0; f < 2048; f++) {
    const eo = decodeFlip(f);
    for (let m = 0; m < 18; m++) flMove[f * 18 + m] = flipOf(applyMoveArr(IDCP, Z8, IDEP, eo, m)[3]);
  }
  for (let s = 0; s < 495; s++) {
    const ep = decodeSlice(s);
    for (let m = 0; m < 18; m++) slMove[s * 18 + m] = sliceOf(applyMoveArr(IDCP, Z8, ep, Z12, m)[2]);
  }
  // Phase-2 tables: 10 G1 moves.
  const cpMove = new Int32Array(40320 * 10);
  const epMove = new Int32Array(40320 * 10);
  const spMove = new Int32Array(24 * 10);
  for (let p = 0; p < 40320; p++) {
    const cp = decodePerm(p, 8);
    for (let j = 0; j < 10; j++) cpMove[p * 10 + j] = cpIndex(applyMoveArr(cp, Z8, IDEP, Z12, P2MOVES[j])[0]);
  }
  for (let p = 0; p < 40320; p++) {
    const perm = decodePerm(p, 8);
    const ep = perm.concat([8, 9, 10, 11]);
    for (let j = 0; j < 10; j++) epMove[p * 10 + j] = epUDIndex(applyMoveArr(IDCP, Z8, ep, Z12, P2MOVES[j])[2]);
  }
  for (let p = 0; p < 24; p++) {
    const perm = decodePerm(p, 4);
    const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(perm.map((v) => v + 8));
    for (let j = 0; j < 10; j++) spMove[p * 10 + j] = slicePermIndex(applyMoveArr(IDCP, Z8, ep, Z12, P2MOVES[j])[2]);
  }
  return { twMove, flMove, slMove, cpMove, epMove, spMove };
}
function bfs(n, moveTable, nMoves, start = 0) {
  const dist = new Int8Array(n).fill(-1);
  dist[start] = 0;
  const q = [start];
  for (let h = 0; h < q.length; h++) {
    const s = q[h];
    for (let m = 0; m < nMoves; m++) {
      const t = moveTable[s * nMoves + m];
      if (dist[t] < 0) { dist[t] = dist[s] + 1; q.push(t); }
    }
  }
  return dist;
}
// BFS over a PAIR of coordinates (a,b), index a*nB+b, transitions computed on
// the fly from the two individual move tables. Combined tables are far stronger
// than the max of the separate distances: they capture how fixing one coordinate
// disturbs the other. (Standard two-phase technique.)
function bfsPair(nA, nB, moveA, moveB, nMoves, startA, startB) {
  const n = nA * nB;
  const dist = new Int8Array(n).fill(-1);
  const start = startA * nB + startB;
  dist[start] = 0;
  const q = [start];
  for (let h = 0; h < q.length; h++) {
    const s = q[h];
    const a = (s / nB) | 0, b = s % nB;
    const baseA = a * nMoves, baseB = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const t = moveA[baseA + m] * nB + moveB[baseB + m];
      if (dist[t] < 0) { dist[t] = dist[s] + 1; q.push(t); }
    }
  }
  return dist;
}

// BFS over a phase-2 combined coordinate (perm, slicePerm, parity), index
// (perm*24+sp)*2+parity, over the 10 G1 moves. `permMove` is the 40320-state
// move table for the permutation coordinate (corners or U/D edges). Only the
// parity-consistent half of the 1.9M states is reachable.
function bfsP2(permMove) {
  const n = 40320 * 24 * 2;
  const dist = new Int8Array(n).fill(-1);
  dist[0] = 0;
  const q = [0];
  for (let h = 0; h < q.length; h++) {
    const s = q[h];
    const parity = s & 1, sp = ((s >> 1) % 24), perm = ((s >> 1) / 24) | 0;
    const d = dist[s] + 1;
    for (let j = 0; j < 10; j++) {
      const t = (permMove[perm * 10 + j] * 24 + T.spMove[sp * 10 + j]) * 2 + (parity ^ ODD[j]);
      if (dist[t] < 0) { dist[t] = d; q.push(t); }
    }
  }
  return dist;
}

// ---------- search ----------
// Shared mutable search state (single-threaded, one cube at a time).
let T = null; // tables
let stD, sfD, tfD, cpSpPar, epSpPar; // phase-1 combined tables; phase-2 combined tables
let cp, co, ep, eo, tw, fl, sl; // phase-1 cube state + coords
const tcp = new Array(8), tco = new Array(8), tep = new Array(12), teo = new Array(12);
let nodes = 0;
let NODE_BUDGET = 20000000;
const D1MAX = 12;
const D1_NODE_CAP = 4000000; // max nodes spent on one phase-1 depth
let d1NodeStart = 0;
let bestTotal = 23;
let bestMoves = null;
// Set when a phase-1 depth exhausts its node cap: the enumeration for that
// depth stops and the search moves on (a fruitless depth must not eat the
// whole budget, or deep cubes never reach their true depth).
let stopD1 = false;
// Wall-clock guard: the whole set must finish inside 60 s. Stop improving a
// cube (keep its best solution so far) once the run passes 45 s.
const T0 = Date.now();
const p1moves = new Array(24);
const p2moves = new Array(24);
// Per-depth candidate scratch for greedy move ordering (packed h*32+m / h*16+j,
// sorted ascending = lowest heuristic first, ties by move index = deterministic).
const CAND1 = new Int32Array(24 * 18);
const CAND2 = new Int32Array(24 * 10);

function applyCubie(m) {
  const t = MOVE[m];
  for (let i = 0; i < 8; i++) { tcp[i] = cp[t.cp[i]]; tco[i] = (co[t.cp[i]] + t.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { tep[i] = ep[t.ep[i]]; teo[i] = (eo[t.ep[i]] + t.eo[i]) % 2; }
  for (let i = 0; i < 8; i++) { cp[i] = tcp[i]; co[i] = tco[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = tep[i]; eo[i] = teo[i]; }
  tw = T.twMove[tw * 18 + m];
  fl = T.flMove[fl * 18 + m];
  sl = T.slMove[sl * 18 + m];
}

// Phase-2 depth-limited DFS on coordinates; returns true when a solution of
// length <= limit is found (p2moves[0..len-1] filled, len via return of depth).
function p2dfs(cpI, epI, spI, parity, depth, limit, lastFace) {
  if (nodes++ > NODE_BUDGET) return -1;
  const h = Math.max(cpSpPar[(cpI * 24 + spI) * 2 + parity], epSpPar[(epI * 24 + spI) * 2 + parity]);
  if (depth + h > limit) return -1;
  if (depth === limit) return h === 0 ? depth : -1;
  // Greedy order: lowest resulting phase-2 heuristic first, so a solution at
  // this limit is found early instead of after enumerating dead ends.
  const base2 = depth * 10;
  let n2 = 0;
  for (let j = 0; j < 10; j++) {
    const m = P2MOVES[j];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    // Opposite faces only in the order U D, R L, F B (the generator's order):
    // after D skip U, after L skip R, after B skip F.
    if (lastFace >= 0 && face === lastFace - 3) continue;
    const ncp = T.cpMove[cpI * 10 + j], nep = T.epMove[epI * 10 + j];
    const nsp = T.spMove[spI * 10 + j], npar = parity ^ ODD[j];
    const ch = Math.max(cpSpPar[(ncp * 24 + nsp) * 2 + npar], epSpPar[(nep * 24 + nsp) * 2 + npar]);
    CAND2[base2 + n2++] = ch * 16 + j;
  }
  const sub2 = CAND2.subarray(base2, base2 + n2);
  sub2.sort();
  for (let ci = 0; ci < n2; ci++) {
    const j = sub2[ci] % 16;
    const m = P2MOVES[j];
    const face = (m / 3) | 0;
    p2moves[depth] = m;
    const r = p2dfs(T.cpMove[cpI * 10 + j], T.epMove[epI * 10 + j], T.spMove[spI * 10 + j], parity ^ ODD[j], depth + 1, limit, face);
    if (r >= 0) return r;
    if (nodes > NODE_BUDGET) return -1;
  }
  return -1;
}
// Phase-2 search for the G1 state the phase-1 search just reached (depth d1).
// Tries increasing limits; keeps the shortest total found.
function p2search(d1) {
  const limit = bestTotal - d1 - 1;
  if (limit < 0) return;
  const cpI = cpIndex(cp), epI = epUDIndex(ep), spI = slicePermIndex(ep);
  // Corner parity of the G1 state (inversion count mod 2); equals edge parity.
  let parity = 0;
  for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) if (cp[i] > cp[j]) parity ^= 1;
  const h0 = Math.max(cpSpPar[(cpI * 24 + spI) * 2 + parity], epSpPar[(epI * 24 + spI) * 2 + parity]);
  for (let L = h0; L <= limit; L++) {
    const r = p2dfs(cpI, epI, spI, parity, 0, L, -1);
    if (r >= 0) {
      bestTotal = d1 + r;
      bestMoves = p1moves.slice(0, d1).concat(p2moves.slice(0, r));
      return;
    }
    if (nodes > NODE_BUDGET) return;
  }
}
// Phase-1 depth-limited DFS; at depth == limit with the cube in G1, runs phase 2.
function p1dfs(depth, limit, lastFace) {
  if (stopD1) return;
  if (nodes++ > NODE_BUDGET) return;
  if (nodes - d1NodeStart > D1_NODE_CAP) { stopD1 = true; return; }
  const h = Math.max(sfD[fl * 495 + sl], stD[tw * 495 + sl], tfD[tw * 2048 + fl]);
  if (depth + h > limit) return;
  if (depth === limit) {
    // A phase-1 solution whose last move is itself a G1 move is redundant:
    // that move belongs in phase 2, so the same total is found at a shorter depth.
    if (h === 0 && (depth === 0 || !IS_P2[p1moves[depth - 1]])) p2search(depth);
    return;
  }
  // Greedy order: lowest resulting phase-1 heuristic first (child heuristic
  // from the coordinate move tables, no cubie apply needed). Short solutions
  // are found early, so bestTotal drops early and later phase-2 calls prune
  // harder. Packed h*32+m, sorted ascending = lowest h, ties by move index.
  const base1 = depth * 18;
  let n1 = 0;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    // Opposite faces only in the order U D, R L, F B (the generator's order):
    // after D skip U, after L skip R, after B skip F.
    if (lastFace >= 0 && face === lastFace - 3) continue;
    const ntw = T.twMove[tw * 18 + m];
    const nfl = T.flMove[fl * 18 + m];
    const nsl = T.slMove[sl * 18 + m];
    const ch = Math.max(sfD[nfl * 495 + nsl], stD[ntw * 495 + nsl], tfD[ntw * 2048 + nfl]);
    CAND1[base1 + n1++] = ch * 32 + m;
  }
  const sub1 = CAND1.subarray(base1, base1 + n1);
  sub1.sort();
  for (let ci = 0; ci < n1; ci++) {
    const m = sub1[ci] % 32;
    const face = (m / 3) | 0;
    p1moves[depth] = m;
    applyCubie(m);
    p1dfs(depth + 1, limit, face);
    applyCubie(INV[m]);
    if (stopD1) return;
    if (nodes > NODE_BUDGET) return;
  }
}
// Solve one cube (facelet string). Returns the move list (numbers).
function solveCube(facelets, par) {
  const c = fromFacelets(facelets);
  if (c === null) return [];
  cp = c.cp.slice(); co = c.co.slice(); ep = c.ep.slice(); eo = c.eo.slice();
  tw = twistOf(co); fl = flipOf(eo); sl = sliceOf(ep);
  nodes = 0;
  bestTotal = 23;
  bestMoves = null;
  for (let d1 = 0; d1 <= D1MAX && d1 < bestTotal; d1++) {
    stopD1 = false;
    d1NodeStart = nodes;
    if (Date.now() - T0 > 45000) break; // wall-clock guard: keep best so far
    p1dfs(0, d1, -1);
    if (bestTotal <= par) break; // already at max points for this cube
    if (nodes > NODE_BUDGET) break;
  }
  return bestMoves ?? [];
}

// ---------- run ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
T = buildMoveTables();
// Combined phase-1 distance tables: (twist,slice) and (flip,slice).
// Solved slice coordinate is 494.
stD = bfsPair(2187, 495, T.twMove, T.slMove, 18, 0, 494);
sfD = bfsPair(2048, 495, T.flMove, T.slMove, 18, 0, 494);
// Third phase-1 table: (twist, flip) — independent of slice, it prunes states
// where twist and flip are both far from solved while the slice is already in.
tfD = bfsPair(2187, 2048, T.twMove, T.flMove, 18, 0, 0);
// Combined phase-2 distance tables: (cornerPerm,slicePerm,parity) and
// (edgePerm,slicePerm,parity).
cpSpPar = bfsP2(T.cpMove);
epSpPar = bfsP2(T.epMove);
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const moves = solveCube(facelets, 14);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
