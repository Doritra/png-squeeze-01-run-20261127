[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/Doritra/png-squeeze-01-run-20261127/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/Doritra/png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

# png-squeeze-01-run-20261127

Lossless PNG re-encoder: reads the 8 screenshots from `/input/<id>/image.png`
and writes the smallest valid PNG for each to `/output/<id>/image.png`.

`main.ts` is a single self-contained Node 22 program (only Node builtins).
One run answers all 8 images, deterministically, in ~28 s on one CPU.

Pipeline per image:

1. Decode to RGBA (full PNG reader: bit depth 8, colour types 0/2/3/4/6).
2. Screen colour forms — palette by count, by luminance and by
   first-occurrence order (≤256 colours), grey/RGB/RGBA, with a tRNS key
   when a single transparent value exists — each with fixed, minimum-sum,
   fewest-pairs and per-row brute-force filters, weighed by zlib-6.
3. Re-encode the winner with a zopfli-style optimal-parse deflate written
   here: 18-bit hash-chain LZ77 (row-stride candidates, plus the nearest
   cheap match alongside the longest), DP shortest path over
   length-symbol transitions, dynamic Huffman with a zlib-style overflow
   fix, 262144-byte blocks, two iterations.

Practice-set score (kit scorer, 1 CPU): **749,839 / 1,000,000**
(house baseline fixed-paeth: 420,399). All 8 instances exact, and two runs
write byte-identical outputs.

Run it: `node main.ts` (reads `/input`, writes `/output`).
