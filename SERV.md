# SERV

Signed Evidence Ratio Voting: a new splat training strategy for [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio)
(`--strategy serv`). A patch on LichtFeld Studio `6b2dc48452`, December 2026.
Licence: as LichtFeld Studio (GPL-3.0-or-later, see `LICENSE` and `LICENSE-EXCEPTION.txt`).

The method and its test results are described in [the paper](https://github.com/JuanRafaelSalas/serv/blob/main/paper/serv.pdf).

## Status

This is a port to the public FastGS renderer. SERV was developed and measured on a different, unpublished
renderer. It builds on Windows. It has been [benchmarked on two public scenes](https://github.com/JuanRafaelSalas/serv/blob/main/docs/SERV_HISTORY.md#9-public-benchmark):
higher PSNR than MRNF on both, at about 1.8 times the training time. The numbers below are from the development build.

## Development record (for you and your AI assistant)

Point your LLM at these before you ask it to improve SERV:

- [SERV_BRIEF.md](https://github.com/JuanRafaelSalas/serv/blob/main/docs/SERV_BRIEF.md): start here. Best settings, what worked, what failed, open problems.
- [SERV_HISTORY.md](https://github.com/JuanRafaelSalas/serv/blob/main/docs/SERV_HISTORY.md): every version, scores by scene, dead ends, the public benchmark.
- [SERV_RUNS.csv](https://github.com/JuanRafaelSalas/serv/blob/main/docs/SERV_RUNS.csv): 313 recorded runs with their settings and scores.

## Where it is

- `src/training/strategies/serv.cpp`, `serv.hpp`: the strategy.
- `src/training/rasterization/fastgs/rasterization/src/serv.cu` and `include/serv_*`: the GPU parts.
- `serv/serv_v7.json`: the current settings. Most are `SERV_*` environment variables.

## Run

Fetch the submodule first (`git submodule update --init external/libvterm`), build as for LichtFeld Studio
(`docs/building_and_distribution.md`), then:

```
python serv/run.py --exe build/LichtFeld-Studio.exe --data <COLMAP dataset> --out runs/serv
python serv/run.py --exe build/LichtFeld-Studio.exe --data <COLMAP dataset> --out runs/mrnf --method mrnf
```

The defaults (600k cap, 180k final splats) suit a scene the size of Home (320). Raise `--cap` and `--target` for larger scenes.
v7 ends with 14,000 POPSpa steps. SERV needs headless training, no `--gut`,
and SH degree 1.

## Results on the development build

30k steps and equal final splat count, against MRNF + POPSpa, on four indoor captures. Held-out photos,
exported PLYs scored by one separate LichtFeld build.

| Capture | SERV LPIPS ↓ | MRNF LPIPS ↓ | SERV PSNR ↑ | MRNF PSNR ↑ |
|---|---|---|---|---|
| Home (320) | 0.205 | 0.208 | 24.72 | 25.35 |
| Home (2,514) | 0.191 | 0.192 | 25.52 | 26.15 |
| Home (3,542) | 0.224 | 0.226 | 25.67 | 26.33 |
| Home (256) | 0.166 | 0.163 | 26.30 | 26.58 |

SERV has the better LPIPS on three of the four, by small margins, and on Home (320) left far less fog in novel
views (0.52% against 5.16% of pixels). PSNR is the next target, with 0.28 to 0.66 dB to close.

## Help push it further

- Measuring the port, and public scenes such as Mip-NeRF 360.
- Pushing PSNR past MRNF.
- Even cleaner plain walls, where photos give little depth evidence.
- Fewer settings.
