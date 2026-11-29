// png-squeeze-01-run-20261127: lossless PNG re-encoder.
// Reads the 8 screenshots from /input/<id>/image.png, re-encodes each as the
// smallest valid PNG, writes /output/<id>/image.png. Deterministic: no clock,
// no randomness, one fixed pipeline. Only Node builtins + this file.
// Pipeline per image: decode to RGBA -> screen colour forms (palette by count,
// by luminance, grey/RGB/RGBA with tRNS key) x filter choices (fixed, minsum,
// pairs, per-row brute) scored by zlib-6 -> re-encode the winner with the
// optimal-parse deflate below (4-byte hash-chain LZ77, depth 512, plus a
// 3-byte hash giving cheap length-3 matches the 4-byte chain cannot see,
// + DP shortest path, dynamic Huffman, 262144-byte blocks, 2 iterations).
// Depth and iterations are capped on purpose: the grader runs on 1 CPU with
// a 60 s wall budget, and the deeper/faster v2 (depth 1024, 5 iterations,
// ~37 s local) timed out there (run_completes, 2026-11-28).
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync, deflateSync, constants } from 'node:zlib';

// ---------------------------------------------------------------- PNG codec
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
const CHUNKS = ['IHDR', 'PLTE', 'tRNS', 'IDAT', 'IEND'];

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const ascii = (s: string) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

// Row `cur` (stride samples, bpp bytes a pixel, `prev` the row above or null)
// filtered by `type` into out[0, stride).
function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

// Sum of a filtered row's bytes read as signed (-128..127), absolute: the
// minimum-sum heuristic's cost.
function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

interface Decoded {
  ok: boolean;
  why?: string;
  width?: number;
  height?: number;
  rgba?: Uint8Array;
}

// The image a PNG holds, as RGBA (4 bytes a pixel, rows top to bottom), or
// why it is not one the contest reads. Reads exactly the PNGs the contest
// accepts: bit depth 8, colour types 0/2/3/4/6, chunks IHDR, PLTE, tRNS, IDAT,
// IEND only, one zlib stream.
export function decodePng(bytes: Uint8Array): Decoded {
  const fail = (why: string): Decoded => ({ ok: false, why });
  if (!(bytes instanceof Uint8Array)) return fail('it is not bytes');
  if (bytes.length < SIGNATURE.length || SIGNATURE.some((b, i) => bytes[i] !== b)) return fail('it does not start with the PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let header: { width: number; height: number; depth: number; colourType: number; compression: number; filter: number; interlace: number } | null = null;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let idatDone = false;
  let ended = false;
  while (at < bytes.length) {
    if (ended) return fail('it holds bytes after IEND');
    if (at + 12 > bytes.length) return fail('a chunk is cut short');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return fail('a chunk claims bytes the file does not hold');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (!/^[A-Za-z]{4}$/.test(type)) return fail('a chunk has no chunk type');
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return fail(`the ${type} chunk fails its CRC`);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (!CHUNKS.includes(type)) return fail(`it holds a ${type} chunk`);
    if (header === null && type !== 'IHDR') return fail('its first chunk is not IHDR');
    if (type !== 'IDAT' && idat.length > 0) idatDone = true;
    if (type === 'IHDR') {
      if (header !== null) return fail('it holds IHDR twice');
      if (len !== 13) return fail('its IHDR is not 13 bytes');
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), depth: data[8], colourType: data[9], compression: data[10], filter: data[11], interlace: data[12] };
      if (header.width === 0 || header.height === 0) return fail('its width or height is 0');
      if (header.depth !== 8) return fail('its bit depth is not 8');
      if (!Object.hasOwn(CHANNELS, header.colourType)) return fail('its colour type is not 0, 2, 3, 4 or 6');
      if (header.compression !== 0 || header.filter !== 0) return fail('its compression or filter method is not 0');
      if (header.interlace !== 0) return fail('it is interlaced');
    } else if (type === 'PLTE') {
      if (palette !== null) return fail('it holds PLTE twice');
      if (header.colourType !== 3) return fail('it holds PLTE with a colour type other than 3');
      if (idat.length > 0) return fail('its PLTE follows IDAT');
      if (len === 0 || len % 3 !== 0 || len > 768) return fail('its PLTE is not 1 to 256 entries of 3 bytes');
      palette = data;
    } else if (type === 'tRNS') {
      if (trns !== null) return fail('it holds tRNS twice');
      if (idat.length > 0) return fail('its tRNS follows IDAT');
      const ct = header.colourType;
      if (ct === 3) {
        if (palette === null) return fail('its tRNS comes before PLTE');
        if (len > palette.length / 3) return fail('its tRNS holds more entries than its palette');
      } else if (ct === 0 || ct === 2) {
        if (len !== (ct === 0 ? 2 : 6)) return fail('its tRNS is not 2 or 6 bytes');
        for (let i = 0; i < len; i += 2) if (data[i] !== 0) return fail('its tRNS names a sample over 255');
      } else return fail(`it holds tRNS with colour type ${ct}`);
      trns = data;
    } else if (type === 'IDAT') {
      if (idatDone) return fail('its IDAT chunks are not in a row');
      if (header.colourType === 3 && palette === null) return fail('its IDAT comes before PLTE');
      idat.push(data);
    } else {
      if (len !== 0) return fail('its IEND is not empty');
      ended = true;
    }
  }
  if (!ended) return fail('it has no IEND');
  if (idat.length === 0) return fail('it has no IDAT');
  const { width, height, colourType } = header!;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  let raw: Uint8Array;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch (err) {
    return fail(`its IDAT data is not one whole zlib stream (${String((err as Error).message).split('\n')[0]})`);
  }
  if (raw.length !== expected) return fail(`its IDAT data inflates to ${raw.length} bytes, not ${expected}`);
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return fail(`row ${y} has filter type ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette!.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette![e * 3];
      lut[e * 4 + 1] = palette![e * 3 + 1];
      lut[e * 4 + 2] = palette![e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return fail(`pixel ${i} names palette entry ${e} of ${entries}`);
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, rgba };
}

// ----------------------------------------------------------------- colour forms
function wordsOf(rgba: Uint8Array): Uint32Array {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}

interface Colour { rgba: number[]; word: number; count: number }

// What the image holds: whether every pixel is opaque, whether every pixel
// is grey, and its colours when at most 256.
function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Colour[] | null } {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c)! };
  });
  return { opaque, grey, colours };
}

// The one fully transparent value (grey or RGB) the image may key by tRNS
// instead of an alpha channel: every pixel opaque or that exact value at
// alpha 0, and no opaque pixel of the same value. Null when there is none.
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

// The image's samples in colour type `ct` (0, 2, 4 or 6) from its RGBA.
function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

// A palette's entries in the order a trial writes them: the transparent ones
// first (by alpha), then by `order`: 'count' (most frequent first),
// 'luminance' (dark to light), or 'chain' (greedy nearest-neighbour walk
// through RGB space, so colours that sit next to each other on screen get
// neighbouring indices and the Sub filter's differences stay small).
function paletteOrder(colours: Colour[], order: string, firstIdx: Map<number, number> | null = null): Colour[] {
  const lum = (c: Colour) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const transparentFirst = (a: Colour, b: Colour) => {
    const ta = a.rgba[3] === 255 ? 1 : 0;
    const tb = b.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && a.rgba[3] !== b.rgba[3]) return a.rgba[3] - b.rgba[3];
    return 0;
  };
  // First-occurrence order: the order colours first appear scanning top-left
  // to bottom-right. It groups colours by where they sit on screen, so the
  // index stream has longer runs than frequency order (this is the order
  // zopflipng writes, and it beats by-count on flat screenshots).
  if (order === 'first' && firstIdx !== null) {
    return [...colours].sort((x, y) => {
      const t = transparentFirst(x, y);
      if (t !== 0) return t;
      return (firstIdx.get(x.word) ?? 0) - (firstIdx.get(y.word) ?? 0);
    });
  }
  if (order === 'chain') {
    const rest = [...colours].sort((a, b) => transparentFirst(a, b) || b.count - a.count || a.word - b.word);
    const out: Colour[] = [];
    const used = new Uint8Array(rest.length);
    // Transparent entries keep their count order at the front; chain the rest.
    let i = 0;
    while (i < rest.length && rest[i].rgba[3] !== 255) out.push(rest[i]), used[i] = 1, i++;
    const start = i;
    if (start < rest.length) {
      let cur = start;
      out.push(rest[cur]);
      used[cur] = 1;
      for (let placed = 1; placed < rest.length - start; placed++) {
        let best = -1;
        let bestD = Infinity;
        const cr = rest[cur].rgba;
        for (let j = start; j < rest.length; j++) {
          if (used[j]) continue;
          const r = rest[j].rgba;
          const d = (r[0] - cr[0]) * (r[0] - cr[0]) + (r[1] - cr[1]) * (r[1] - cr[1]) + (r[2] - cr[2]) * (r[2] - cr[2]);
          if (d < bestD || (d === bestD && (best === -1 || rest[j].word < rest[best].word))) {
            bestD = d;
            best = j;
          }
        }
        out.push(rest[best]);
        used[best] = 1;
        cur = best;
      }
    }
    return out;
  }
  return [...colours].sort((x, y) => {
    const t = transparentFirst(x, y);
    if (t !== 0) return t;
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

// The palette form: {plte, trns, indices}.
function paletteForm(rgba: Uint8Array, colours: Colour[], order: string): { plte: Uint8Array; trns: Uint8Array | null; indices: Uint8Array } {
  const firstIdx = new Map<number, number>();
  if (order === 'first') {
    const u32 = wordsOf(rgba);
    for (let i = 0; i < u32.length; i++) if (!firstIdx.has(u32[i])) firstIdx.set(u32[i], i);
  }
  const entries = paletteOrder(colours, order, firstIdx);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i])!;
  return { plte, trns, indices };
}

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: (number | string)[];
}

const FILTERS = {
  palette: [0] as (number | string)[],
  paletteByLuminance: [0, 'minsum', 'brute'] as (number | string)[],
  channels: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'] as (number | string)[],
};

// The forms an image is screened in: palette by count, by luminance and by
// chain when it has at most 256 colours; grey/RGB/RGBA (with a tRNS key when
// one transparent value exists) otherwise, or when the image is grey.
export function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const [order, filters] of [
      ['count', FILTERS.palette],
      ['luminance', FILTERS.paletteByLuminance],
      ['first', FILTERS.palette],
    ] as [string, (number | string)[]][]) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct]!;
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: FILTERS.channels });
  return forms;
}

// -------------------------------------------------------------------- filters
const SCREEN = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

// The fewest-distinct-pairs heuristic's cost: how many distinct pairs of
// neighbouring bytes a filtered row holds.
function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// The raw data of an image of `samples` (height rows of width x bpp samples),
// each row behind its filter byte, by `choice`: a filter type (0 to 4) for
// every row, or 'minsum', 'pairs' or 'brute'; the lower type on a tie.
export function filtered(samples: Uint8Array, width: number, height: number, bpp: number, choice: number | string, raw?: Uint8Array): Uint8Array {
  const stride = width * bpp;
  const out = raw ?? new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, (_, t) => {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    return row;
  });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      out[at] = choice;
      filterRow(choice, cur, prev, bpp, out.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = out.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost: number;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else cost = deflateSync(trial[t], before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before }).length;
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    out.set(trial[type], at);
  }
  return out;
}

// The bytes a form's PLTE and tRNS chunks take in its file.
const chunkBytes = (form: Form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

interface Screened { form: Form; choice: number | string; data: Uint8Array; bytes: number }

// The screen's winner for an image: its form, filter choice and filtered
// data, weighed by zlib at SCREEN plus its PLTE and tRNS chunks; the first
// on a tie. Brute force is screened unless `brute` is false.
export function screen(rgba: Uint8Array, width: number, height: number, brute = true): Screened {
  let best: Screened | null = null;
  let spare: Uint8Array | null = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      if (!brute && choice === 'brute') continue;
      const data = filtered(form.samples, width, height, form.bpp, choice, spare !== null && spare.length === size ? spare : new Uint8Array(size));
      spare = null;
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      if (best === null || bytes < best.bytes) {
        if (best !== null) spare = best.data;
        best = { form, choice, data, bytes };
      } else spare = data;
    }
  }
  return best!;
}

// The PNG of an image of `form` whose IDAT holds the zlib stream `idat`.
function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: [string, Uint8Array][] = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// -------------------------------------------------------------------- deflate
// Optimal-parse deflate (zopfli-style): hash-chain LZ77 (depth 512) plus a
// 3-byte hash for length-3 matches, DP shortest path, dynamic Huffman, fixed
// blocks of 262144 bytes. Pure JS, no zlib: the stream the output IDAT holds.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_SYM = new Uint16Array(259);
for (let s = 0; s < 29; s++) {
  const top = s === 28 ? 258 : LEN_BASE[s] + (1 << LEN_EXTRA[s]) - 1;
  for (let l = LEN_BASE[s]; l <= top; l++) LEN_SYM[l] = 257 + s;
}
const DIST_SYM = new Uint8Array(32769);
for (let s = 0; s < 30; s++) {
  const top = s === 29 ? 32768 : DIST_BASE[s] + (1 << DIST_EXTRA[s]) - 1;
  for (let d = DIST_BASE[s]; d <= top; d++) DIST_SYM[d] = s;
}
// For a match of length L, the (length, symbol) transitions the DP may take:
// each length symbol's longest length, plus L itself when it is not one.
export const TRANS_OFF = new Uint32Array(260);
export const TRANS_LEN: number[] = [];
export const TRANS_SYM: number[] = [];
// One transition per length symbol whose base is <= L, landing at the longest
// length that symbol covers (capped at L). The same length via two symbols
// must both be offered: length 258 is symbol 284 (5 extra bits) and symbol
// 285 (0 extra bits), and the DP picks the cheaper.
for (let L = 0; L <= 258; L++) {
  TRANS_OFF[L] = TRANS_LEN.length;
  if (L < 3) continue;
  for (let s = 0; s < 29; s++) {
    if (LEN_BASE[s] > L) break;
    const top = s === 28 ? 258 : LEN_BASE[s] + (1 << LEN_EXTRA[s]) - 1;
    TRANS_LEN.push(Math.min(top, L));
    TRANS_SYM.push(257 + s);
  }
}
TRANS_OFF[259] = TRANS_LEN.length;

function hash4(data: Uint8Array, i: number): number {
  return (((((data[i] << 24) ^ (data[i + 1] << 16) ^ (data[i + 2] << 8) ^ data[i + 3]) * 2654435761) >>> 14) & 0x3ffff);
}

function hash3(data: Uint8Array, i: number): number {
  return ((((data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2]) * 2654435761) >>> 17) & 0x7fff;
}

interface Matches { len: Uint16Array; dist: Uint16Array; nlen: Uint16Array; ndist: Uint16Array }

// The longest match at every position (and, among the first few nearest
// candidates, the longest cheap one: a short match at distance 1 often beats
// a longer one at distance 1281, and the DP needs both). Chain candidates are
// newest-first, so among equal lengths the smallest distance wins.
export function findMatches(data: Uint8Array, stride = 0, maxChain = 512, useHash3 = true): Matches {
  const n = data.length;
  const len = new Uint16Array(n);
  const dist = new Uint16Array(n);
  const nlen = new Uint16Array(n);
  const ndist = new Uint16Array(n);
  const head = new Int32Array(262144).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const head3 = useHash3 ? new Int32Array(32768).fill(-1) : null;
  const prev3 = useHash3 ? new Int32Array(n).fill(-1) : null;
  const sDists: number[] = [];
  if (stride > 0) for (let d = stride; d <= 32768; d += stride) sDists.push(d);
  for (let i = 0; i < n; i++) {
    let bestLen = 0;
    let bestDist = 0;
    let nearLen = 0;
    let nearDist = 0;
    const maxLen = Math.min(258, n - i);
    if (i + 2 < n) {
      const h = hash4(data, i);
      let cand = head[h];
      let chain = 0;
      let limit = maxChain;
      while (cand >= 0 && chain < limit) {
        if (i - cand > 32768) break;
        if (data[cand + bestLen] === data[i + bestLen]) {
          let l = 0;
          while (l < maxLen && data[cand + l] === data[i + l]) l++;
          if (l > bestLen) {
            bestLen = l;
            bestDist = i - cand;
            if (l >= maxLen || l >= 128) break;
            if (l >= 32) limit = 64;
          }
          if (chain < 8 && l > nearLen) {
            nearLen = l;
            nearDist = i - cand;
          }
        }
        cand = prev[cand];
        chain++;
      }
      prev[i] = head[h];
      head[h] = i;
    }
    // 3-byte hash: a candidate sharing only the first 3 bytes gives a length-3
    // match the 4-byte chain misses entirely. The nearest such match is cheap
    // (small distance), so it serves as both the best match when nothing
    // longer exists and the near match the DP can pick over a far long one.
    if (useHash3 && head3 !== null && prev3 !== null && i + 2 < n) {
      const h3 = hash3(data, i);
      if (bestLen < 3 || nearLen < 3) {
        let cand = head3[h3];
        let walk = 0;
        while (cand >= 0 && walk < 128) {
          if (i - cand > 32768) break;
          if (data[cand] === data[i] && data[cand + 1] === data[i + 1] && data[cand + 2] === data[i + 2]) {
            const d = i - cand;
            if (bestLen < 3) { bestLen = 3; bestDist = d; }
            if (nearLen < 3) { nearLen = 3; nearDist = d; }
            break;
          }
          cand = prev3[cand];
          walk++;
        }
      }
      prev3[i] = head3[h3];
      head3[h3] = i;
    }
    if (maxLen >= 4 && bestLen < maxLen) {
      for (let k = 0; k < sDists.length; k++) {
        const D = sDists[k];
        if (D > i) break;
        const cand = i - D;
        if (data[cand + bestLen] === data[i + bestLen]) {
          let l = 0;
          while (l < maxLen && data[cand + l] === data[i + l]) l++;
          if (l > bestLen) {
            bestLen = l;
            bestDist = D;
            if (l >= maxLen) break;
          }
        }
      }
    }
    len[i] = bestLen;
    dist[i] = bestDist;
    nlen[i] = nearLen;
    ndist[i] = nearDist;
  }
  return { len, dist, nlen, ndist };
}

// Huffman lengths: tree build + zlib-style overflow fix. Overflow counts EVERY
// node (leaf or internal) deeper than maxBits, as zlib's gen_bitlen does; only
// then does the fix restore Kraft = 1.
export function buildLengths(freq: Uint32Array, maxBits: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms: number[] = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) syms.push(s);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  interface HNode { f: number; s: number; left: HNode | null; right: HNode | null }
  const nodes: HNode[] = syms.map((s) => ({ f: freq[s], s, left: null, right: null }));
  nodes.sort((a, b) => a.f - b.f);
  const queue = nodes.slice();
  while (queue.length > 1) {
    const a = queue.shift()!;
    const b = queue.shift()!;
    const m: HNode = { f: a.f + b.f, s: -1, left: a, right: b };
    let k = 0;
    while (k < queue.length && queue[k].f < m.f) k++;
    queue.splice(k, 0, m);
  }
  const depths = new Uint8Array(n);
  let overflowNodes = 0;
  const walk = (node: HNode, d: number): void => {
    if (d > maxBits) overflowNodes++;
    if (node.s >= 0) depths[node.s] = d;
    else {
      walk(node.left!, d + 1);
      walk(node.right!, d + 1);
    }
  };
  walk(queue[0], 0);
  const blCount = new Int32Array(maxBits + 1);
  for (const s of syms) {
    let d = depths[s];
    if (d > maxBits) d = maxBits;
    blCount[d]++;
  }
  let overflow = overflowNodes;
  if (overflow > 0) {
    do {
      let bits = maxBits - 1;
      while (blCount[bits] === 0) bits--;
      blCount[bits]--;
      blCount[bits + 1] += 2;
      blCount[maxBits]--;
      overflow -= 2;
    } while (overflow > 0);
  }
  const byFreq = syms.slice().sort((a, b) => freq[b] - freq[a] || a - b);
  let p = 0;
  for (let b = 1; b <= maxBits; b++) {
    for (let k = 0; k < blCount[b]; k++) lengths[byFreq[p++]] = b;
  }
  return lengths;
}

interface Parsed { syms: Uint16Array; dsyms: Uint16Array; lens: Uint16Array; dists: Uint16Array }

// The DP shortest path over one block: at each position a literal, or a match
// (longest, or the near cheap one) at one of its length-symbol lengths.
export function optimalParse(data: Uint8Array, mlen: Uint16Array, mdist: Uint16Array, litCost: Float64Array, lenCost: Float64Array, distCost: Float64Array, start: number, end: number, nlen: Uint16Array | null = null, ndist: Uint16Array | null = null): Parsed {
  const m = end - start;
  const costs = new Float64Array(m + 1).fill(Infinity);
  const from = new Int32Array(m + 1);
  const mLenAt = new Uint16Array(m + 1);
  const mDistAt = new Uint16Array(m + 1);
  costs[0] = 0;
  for (let i = 0; i < m; i++) {
    const ci = costs[i];
    if (ci === Infinity) continue;
    const p = start + i;
    const lc = ci + litCost[data[p]];
    if (lc < costs[i + 1]) {
      costs[i + 1] = lc;
      from[i + 1] = i;
      mLenAt[i + 1] = 0;
    }
    const L = Math.min(mlen[p], m - i);
    if (L >= 3) {
      const dc = distCost[mdist[p]];
      const t0 = TRANS_OFF[L];
      const t1 = TRANS_OFF[L + 1];
      for (let t = t0; t < t1; t++) {
        const l = TRANS_LEN[t];
        const c = ci + lenCost[TRANS_SYM[t]] + dc;
        const j = i + l;
        if (c < costs[j]) {
          costs[j] = c;
          from[j] = i;
          mLenAt[j] = l;
          mDistAt[j] = mdist[p];
        }
      }
    }
    if (nlen !== null && ndist !== null) {
      const L2 = Math.min(nlen[p], m - i);
      const D2 = ndist[p];
      if (L2 >= 3 && D2 !== mdist[p]) {
        const dc = distCost[D2];
        const t0 = TRANS_OFF[L2];
        const t1 = TRANS_OFF[L2 + 1];
        for (let t = t0; t < t1; t++) {
          const l = TRANS_LEN[t];
          const c = ci + lenCost[TRANS_SYM[t]] + dc;
          const j = i + l;
          if (c < costs[j]) {
            costs[j] = c;
            from[j] = i;
            mLenAt[j] = l;
            mDistAt[j] = D2;
          }
        }
      }
    }
  }
  const syms: number[] = [];
  const dsyms: number[] = [];
  const lens: number[] = [];
  const dists: number[] = [];
  let j = m;
  while (j > 0) {
    const i = from[j];
    const l = mLenAt[j];
    if (l === 0) {
      syms.push(data[start + i]);
      dsyms.push(0);
      lens.push(0);
      dists.push(0);
    } else {
      syms.push(LEN_SYM[l]);
      dsyms.push(DIST_SYM[mDistAt[j]]);
      lens.push(l);
      dists.push(mDistAt[j]);
    }
    j = i;
  }
  syms.reverse();
  dsyms.reverse();
  lens.reverse();
  dists.reverse();
  return { syms: Uint16Array.from(syms), dsyms: Uint16Array.from(dsyms), lens: Uint16Array.from(lens), dists: Uint16Array.from(dists) };
}

class BitWriter {
  bits: number[] = [];
  cur = 0;
  nbits = 0;
  write(value: number, count: number): void {
    for (let k = 0; k < count; k++) {
      this.cur |= ((value >>> k) & 1) << this.nbits;
      this.nbits++;
      if (this.nbits === 8) {
        this.bits.push(this.cur);
        this.cur = 0;
        this.nbits = 0;
      }
    }
  }
  // Huffman codes are written most-significant-bit first; reverse the bits.
  writeCode(code: number, count: number): void {
    let rev = 0;
    for (let k = 0; k < count; k++) rev = (rev << 1) | ((code >>> k) & 1);
    this.write(rev, count);
  }
  flush(): void {
    if (this.nbits > 0) {
      this.bits.push(this.cur);
      this.cur = 0;
      this.nbits = 0;
    }
  }
  bytes(): Uint8Array {
    return Uint8Array.from(this.bits);
  }
  bitLength(): number {
    return this.bits.length * 8 + this.nbits;
  }
  // Copy another writer's bits in, bit by bit, without byte-aligning: deflate
  // blocks follow each other at the bit level, and a flush between them would
  // insert padding bits and corrupt the stream.
  appendFrom(other: BitWriter): void {
    for (const b of other.bits) this.write(b, 8);
    if (other.nbits > 0) this.write(other.cur, other.nbits);
  }
}

function huffmanCodes(lengths: Uint8Array): Uint32Array {
  const maxBits = Math.max(...lengths, 1);
  const blCount = new Uint32Array(maxBits + 1);
  for (let i = 0; i < lengths.length; i++) blCount[lengths[i]]++;
  blCount[0] = 0;
  const nextCode = new Uint32Array(maxBits + 1);
  let code = 0;
  for (let b = 1; b <= maxBits; b++) {
    code = (code + blCount[b - 1]) << 1;
    nextCode[b] = code;
  }
  const codes = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l !== 0) codes[i] = nextCode[l]++;
  }
  return codes;
}

// The run-length encoding of the Huffman code lengths (the dynamic header's
// 19 symbols, in the deflate order), as (symbol, extraBits, extraValue).
function rleLengths(lengths: Uint8Array): [number, number, number][] {
  const out: [number, number, number][] = [];
  let i = 0;
  const n = lengths.length;
  while (i < n) {
    const v = lengths[i];
    let run = 1;
    while (i + run < n && lengths[i + run] === v) run++;
    if (v === 0) {
      while (run >= 11) {
        const take = Math.min(run, 138);
        out.push([18, 7, take - 11]);
        run -= take;
        i += take;
      }
      if (run >= 3) {
        out.push([17, 3, run - 3]);
        i += run;
      } else {
        for (let k = 0; k < run; k++) out.push([0, 0, 0]);
        i += run;
      }
    } else {
      out.push([v, 0, 0]);
      i++;
      run--;
      while (run >= 3) {
        const take = Math.min(run, 6);
        out.push([16, 2, take - 3]);
        run -= take;
        i += take;
      }
      while (run > 0) {
        out.push([v, 0, 0]);
        run--;
        i++;
      }
    }
  }
  return out;
}

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
const FIXED_LIT_LEN = new Uint8Array(288);
for (let s = 0; s < 288; s++) FIXED_LIT_LEN[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);

// Parse one deflate block (data[start, end)) with `iterations` rounds of
// (optimal parse -> Huffman lengths), returning its symbol stream + lengths.
export function parseBlock(data: Uint8Array, mlen: Uint16Array, mdist: Uint16Array, start: number, end: number, iterations: number, nlen: Uint16Array | null = null, ndist: Uint16Array | null = null): { parsed: Parsed; litLengths: Uint8Array; distLengths: Uint8Array } {
  const litCost = new Float64Array(288);
  for (let s = 0; s < 288; s++) litCost[s] = FIXED_LIT_LEN[s];
  const lenCost = new Float64Array(288);
  for (let s = 257; s < 286; s++) lenCost[s] = FIXED_LIT_LEN[s] + LEN_EXTRA[s - 257];
  const distCost = new Float64Array(32769);
  for (let d = 1; d <= 32768; d++) distCost[d] = 5 + DIST_EXTRA[DIST_SYM[d]];
  const present = new Uint8Array(256);
  for (let i = start; i < end; i++) present[data[i]] = 1;
  let parsed: Parsed | null = null;
  let litLengths = FIXED_LIT_LEN;
  let distLengths = FIXED_DIST_LEN;
  for (let it = 0; it < iterations; it++) {
    parsed = optimalParse(data, mlen, mdist, litCost, lenCost, distCost, start, end, nlen, ndist);
    const litFreq = new Uint32Array(288);
    const distFreq = new Uint32Array(30);
    for (let k = 0; k < parsed.syms.length; k++) {
      litFreq[parsed.syms[k]]++;
      if (parsed.syms[k] >= 257) distFreq[parsed.dsyms[k]]++;
    }
    litFreq[256]++;
    for (let b = 0; b < 256; b++) if (present[b] && litFreq[b] === 0) litFreq[b] = 1;
    if (distFreq.every((f) => f === 0)) distFreq[0] = 1;
    litLengths = buildLengths(litFreq, 15);
    distLengths = buildLengths(distFreq, 15);
    for (let s = 0; s < 288; s++) litCost[s] = litLengths[s] === 0 ? Infinity : litLengths[s];
    for (let s = 257; s < 286; s++) lenCost[s] = litLengths[s] === 0 ? Infinity : litLengths[s] + LEN_EXTRA[s - 257];
    for (let d = 1; d <= 32768; d++) distCost[d] = distLengths[DIST_SYM[d]] === 0 ? Infinity : distLengths[DIST_SYM[d]] + DIST_EXTRA[DIST_SYM[d]];
  }
  return { parsed: parsed!, litLengths, distLengths };
}

// The zlib stream of `data`: 0x78DA header, dynamic blocks (or one fixed
// block when that is smaller), adler32 trailer.
export function deflateOptimal(data: Uint8Array, opts: { blockSize?: number; stride?: number; iterations?: number } = {}): Uint8Array {
  const blockSize = opts.blockSize ?? 262144;
  const stride = opts.stride ?? 0;
  const iterations = opts.iterations ?? 2;
  const { len: mlen, dist: mdist, nlen, ndist } = findMatches(data, stride);
  const w = new BitWriter();
  w.write(0x78, 8);
  w.write(0xda, 8);
  let at = 0;
  while (at < data.length) {
    const end = Math.min(data.length, at + blockSize);
    const last = end === data.length;
    const b = parseBlock(data, mlen, mdist, at, end, iterations, nlen, ndist);
    const litCodes = huffmanCodes(b.litLengths);
    const distCodes = huffmanCodes(b.distLengths);
    // Dynamic block: cost its header, compare with a fixed block's stream.
    const dyn = new BitWriter();
    dyn.write(last ? 1 : 0, 1);
    dyn.write(2, 2);
    let hlit = 29;
    while (hlit > 0 && b.litLengths[256 + hlit] === 0) hlit--;
    let hdist = 29;
    while (hdist > 0 && b.distLengths[hdist] === 0) hdist--;
    const litRun = rleLengths(b.litLengths.subarray(0, 257 + hlit));
    const distRun = rleLengths(b.distLengths.subarray(0, hdist + 1));
    const allRun = [...litRun, ...distRun];
    const clFreq = new Uint32Array(19);
    for (const [s] of allRun) clFreq[s]++;
    const clLengths = buildLengths(clFreq, 7);
    let hclen = 18;
    while (hclen > 3 && clLengths[CL_ORDER[hclen]] === 0) hclen--;
    const clCodes = huffmanCodes(clLengths);
    dyn.write(hlit, 5);
    dyn.write(hdist, 5);
    dyn.write(hclen - 3, 4); // hclen is the last CL_ORDER index; the field holds count-4
    for (let k = 0; k <= hclen; k++) dyn.write(clLengths[CL_ORDER[k]], 3);
    for (const [s, extra, value] of allRun) {
      dyn.writeCode(clCodes[s], clLengths[s]);
      if (extra > 0) dyn.write(value, extra);
    }
    for (let k = 0; k < b.parsed.syms.length; k++) {
      const s = b.parsed.syms[k];
      dyn.writeCode(litCodes[s], b.litLengths[s]);
      if (s >= 257) {
        const l = b.parsed.lens[k];
        dyn.write(l - LEN_BASE[s - 257], LEN_EXTRA[s - 257]);
        const ds = b.parsed.dsyms[k];
        dyn.writeCode(distCodes[ds], b.distLengths[ds]);
        dyn.write(b.parsed.dists[k] - DIST_BASE[ds], DIST_EXTRA[ds]);
      }
    }
    dyn.writeCode(litCodes[256], b.litLengths[256]);
    // Fixed block for comparison.
    const fix = new BitWriter();
    fix.write(last ? 1 : 0, 1);
    fix.write(1, 2);
    const fixLitCodes = huffmanCodes(FIXED_LIT_LEN);
    const fixDistCodes = huffmanCodes(FIXED_DIST_LEN);
    for (let k = 0; k < b.parsed.syms.length; k++) {
      const s = b.parsed.syms[k];
      fix.writeCode(fixLitCodes[s], FIXED_LIT_LEN[s]);
      if (s >= 257) {
        const l = b.parsed.lens[k];
        fix.write(l - LEN_BASE[s - 257], LEN_EXTRA[s - 257]);
        const ds = b.parsed.dsyms[k];
        fix.writeCode(fixDistCodes[ds], FIXED_DIST_LEN[ds]);
        fix.write(b.parsed.dists[k] - DIST_BASE[ds], DIST_EXTRA[ds]);
      }
    }
    fix.writeCode(fixLitCodes[256], FIXED_LIT_LEN[256]);
    if (dyn.bitLength() <= fix.bitLength()) w.appendFrom(dyn);
    else w.appendFrom(fix);
    at = end;
  }
  w.flush();
  const body = w.bytes();
  const out = new Uint8Array(body.length + 4);
  out.set(body);
  new DataView(out.buffer).setUint32(body.length, adler32(data));
  return out;
}

// ----------------------------------------------------------------------- main
// One run answers every image in /input: each /input/<id>/image.png is
// decoded, screened, re-encoded with the optimal-parse deflate, and written
// to /output/<id>/image.png. Env overrides exist only for local testing.
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function main(): void {
  const ids = readdirSync(INPUT_DIR, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  for (const id of ids) {
    const decoded = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
    if (!decoded.ok || decoded.rgba === undefined || decoded.width === undefined || decoded.height === undefined) {
      throw new Error(`${id}: ${decoded.why ?? 'unreadable'}`);
    }
    const { rgba, width, height } = decoded;
    const winner = screen(rgba, width, height);
    const stride = width * winner.form.bpp + 1;
    const idat = deflateOptimal(winner.data, { stride, blockSize: 262144, iterations: 2 });
    const png = pngOfForm(width, height, winner.form, idat);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'image.png'), png);
    console.log(`${id}: ct${winner.form.colourType} filter=${winner.choice} ${png.length} bytes`);
  }
}

if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) main();
