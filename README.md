# Beat the slime mould — entry.py

TaskMarket TSK-SKT97R2S entry: `entry.py` (top level).

**Practice score 81.2 / 100** (5/5 cities beat the real railway; blob 129.5, best recipe 55.6).

| city | score | ours km / real km | people_near ours/real | detour ours/real | cut_off ours/real |
|---|---:|---:|---:|---:|---:|
| Berlin | 55.2 | 509 / 922 | .820 / .642 | 1.291 / 1.499 | 0 / .035 |
| Madrid | 71.6 | 509 / 710 | .821 / .734 | 1.279 / 1.454 | 0 / .128 |
| Seoul | 67.3 | 740 / 1101 | .820 / .725 | 1.297 / 1.422 | 0 / .048 |
| Vienna | 78.8 | 480 / 609 | .820 / .680 | 1.298 / 1.596 | 0 / .271 |
| Warsaw | 133.1 | 560 / 421 | .821 / .509 | 1.235 / 1.586 | 0 / .385 |

## Method
1. MST on the 50 peaks.
2. Greedy shortcut edges: pick the edge with the best all-50-pair mean-detour reduction per km until mean detour <= 1.30.
3. Greedy cut-off chords until cut_off_share < 0.002 (measured 0).
4. Ruin-and-recreate local search: remove an edge, greedily repair detour/cut-off, accept if shorter (2-3 passes, backbone -5%).
5. Grow connected coverage: add short dead-end leaves from existing nodes to nearby population cells, score = new people within 1 km / length, until people_near >= 0.82.

Deterministic (no RNG); uses only numpy / scipy / networkx; reads sys.argv[1] and writes network.json.

## Extra validation
`kit/city.py` was used to generate 17 unseen cities. COVER_TARGET sweep (mean over these 17): .78 -> 118.4, .80 -> 114.8, .82 -> 111.1, .83 -> 112.4, .84 -> 113.9. Practice mean at .82 is 81.2 (at .78 it is 75.0, but London/Tokyo/HongKong-like cities fail with 150).

## Files
- `entry.py` — submission (7.7 KB)
- `score.json` — official score.py output
- `preview.png` — poster from the kit
- `submission.json` — the four-line text