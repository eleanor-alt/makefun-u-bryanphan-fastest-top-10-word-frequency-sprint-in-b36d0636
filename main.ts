// Fastest Top-10 Word Frequency Sprint in Node (make.fun)
//
// Reads the single test file from the input directory, counts lowercase
// a-z words, and writes the ten most frequent words (count descending,
// ties in ascending byte order) to the output file.
//
// Counting uses two stores over the raw input buffer, so no string is
// allocated per word occurrence:
//   - words of up to four letters go to direct counters indexed by a
//     base-26 pack of their letters (26 + 26^2 + 26^3 + 26^4 slots);
//   - longer words go to a custom open-addressing hash table keyed by
//     (start, length) slices of the buffer.
// The hash only picks a probe sequence: every occupied slot is verified
// by comparing the full word bytes (last byte first, because the long
// word families in the tests share long prefixes), so hash collisions
// never merge two different words. Counts live in Int32Arrays, so
// counts past 65,535 are exact. Only the ten answer words are ever
// turned into strings.
//
// Plain JavaScript in a .ts file (the rules allow it): skipping the
// type-strip transform and the node:path import shaves cold-start CPU,
// which the scoring counts.

import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';

const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';

const names = readdirSync(inputDir);
let inName = names[0];
for (const nm of names) {
  if (nm.endsWith('.in')) { inName = nm; break; }
}
const outName = inName.endsWith('.in') ? inName.slice(0, -3) + '.out' : inName + '.out';

const buf = readFileSync(inputDir + '/' + inName);
const n = buf.length;

// --- direct counters for words of 1..4 letters ---
// Index layout: [0,26) length 1, [26,702) length 2, [702,18278)
// length 3, [18278,475254) length 4; within a block the base-26 pack.
const SHORT = 475254;
const sCounts = new Int32Array(SHORT);
const sStarts = new Int32Array(SHORT);
const touched = [];

// --- open-addressing hash table over (start, length) slices of buf ---
let cap = 1 << 16;
let mask = cap - 1;
let hashes = new Uint32Array(cap);
let starts = new Int32Array(cap);
let lens = new Int32Array(cap); // 0 marks an empty slot
let counts = new Int32Array(cap);
let used = 0;

function grow() {
  const oldHashes = hashes, oldStarts = starts, oldLens = lens, oldCounts = counts;
  cap <<= 1;
  mask = cap - 1;
  hashes = new Uint32Array(cap);
  starts = new Int32Array(cap);
  lens = new Int32Array(cap);
  counts = new Int32Array(cap);
  for (let i = 0; i < oldLens.length; i++) {
    const l = oldLens[i];
    if (l === 0) continue;
    const h = oldHashes[i];
    let j = h & mask;
    while (lens[j] !== 0) j = (j + 1) & mask;
    hashes[j] = h;
    starts[j] = oldStarts[i];
    lens[j] = l;
    counts[j] = oldCounts[i];
  }
}

// Count one word of more than four letters occupying buf[s..e);
// hRaw is its FNV-1a hash, accumulated during the scan.
function addWord(s, e, hRaw) {
  // Finalizer mix so similar words spread over the table.
  let h = hRaw ^ (hRaw >>> 16);
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h >>>= 0;
  const wlen = e - s;
  let j = h & mask;
  for (;;) {
    const l = lens[j];
    if (l === 0) {
      hashes[j] = h;
      starts[j] = s;
      lens[j] = wlen;
      counts[j] = 1;
      used++;
      if (used * 5 > cap * 3) grow(); // keep load under 60%
      return;
    }
    if (l === wlen && hashes[j] === h) {
      const a = starts[j];
      // Full byte comparison: a hash match alone never merges words.
      let same = buf[a + wlen - 1] === buf[s + wlen - 1];
      if (same) {
        for (let k = 0; k < wlen - 1; k++) {
          if (buf[a + k] !== buf[s + k]) { same = false; break; }
        }
      }
      if (same) {
        counts[j]++;
        return;
      }
    }
    j = (j + 1) & mask;
  }
}

// --- single scan: a word is a maximal run of bytes a-z ---
let i = 0;
while (i < n) {
  let b = buf[i];
  if (((b - 97) >>> 0) < 26) {
    const s = i;
    let h = 0x811c9dc5 | 0;
    do {
      h = Math.imul(h ^ b, 0x01000193);
      i++;
      if (i >= n) break;
      b = buf[i];
    } while (((b - 97) >>> 0) < 26);
    const wlen = i - s;
    if (wlen <= 4) {
      let pack = buf[s] - 97;
      if (wlen > 1) pack = pack * 26 + (buf[s + 1] - 97);
      if (wlen > 2) pack = pack * 26 + (buf[s + 2] - 97);
      if (wlen > 3) pack = pack * 26 + (buf[s + 3] - 97);
      const idx = wlen === 1 ? pack : wlen === 2 ? 26 + pack : wlen === 3 ? 702 + pack : 18278 + pack;
      if (sCounts[idx] === 0) {
        sStarts[idx] = s;
        touched.push(idx);
      }
      sCounts[idx]++;
    } else {
      addWord(s, i, h);
    }
  } else {
    i++;
  }
}

// --- pick the best ten: count descending, then word ascending ---
// Byte-lexicographic compare of two words inside buf; a word that is a
// prefix of the other comes first. Returns <0, 0 or >0.
function cmpWord(aS, aL, bS, bL) {
  const m = aL < bL ? aL : bL;
  for (let k = 0; k < m; k++) {
    const d = buf[aS + k] - buf[bS + k];
    if (d !== 0) return d;
  }
  return aL - bL;
}

const topS = [];
const topL = [];
const topC = [];

function consider(s, l, c) {
  const m = topC.length;
  if (m === 10) {
    const lastC = topC[9];
    if (c < lastC) return;
    if (c === lastC && cmpWord(s, l, topS[9], topL[9]) > 0) return;
  }
  // Insertion position: walk from the end while the candidate ranks
  // ahead of the entry there.
  let pos = m === 10 ? 9 : m;
  while (pos > 0) {
    const pc = topC[pos - 1];
    if (c > pc || (c === pc && cmpWord(s, l, topS[pos - 1], topL[pos - 1]) < 0)) {
      pos--;
    } else {
      break;
    }
  }
  topS.splice(pos, 0, s);
  topL.splice(pos, 0, l);
  topC.splice(pos, 0, c);
  if (topC.length > 10) {
    topS.pop();
    topL.pop();
    topC.pop();
  }
}

for (let t = 0; t < touched.length; t++) {
  const idx = touched[t];
  const l = idx < 26 ? 1 : idx < 702 ? 2 : idx < 18278 ? 3 : 4;
  consider(sStarts[idx], l, sCounts[idx]);
}
for (let j = 0; j < cap; j++) {
  const l = lens[j];
  if (l !== 0) consider(starts[j], l, counts[j]);
}

// --- write the answer in one go ---
const parts = [];
for (let k = 0; k < topC.length; k++) {
  parts.push(buf.toString('latin1', topS[k], topS[k] + topL[k]) + ' ' + topC[k] + '\n');
}
const outPath = outputDir + '/' + outName;
try {
  writeFileSync(outPath, parts.join(''));
} catch {
  mkdirSync(outputDir, { recursive: true });
  writeFileSync(outPath, parts.join(''));
}
