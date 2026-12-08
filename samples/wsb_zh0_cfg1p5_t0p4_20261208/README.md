# WSB prompt 0 at cfg 1.5, adv-temp 0.4

**Play in the browser:** https://raw.githack.com/xiaol/LiuBai-RWKV/main/samples/wsb_zh0_cfg1p5_t0p4_20261208/player.html

WildSongBench prompt 0 (style request `搞怪,Male Vocals,Mandarin`, 1306 lyric letters, untimed), checkpoint `M_ema_s310000.pt` (step 310000), cfg 1.5, adv-temp 0.4, 24 flow steps, 8 seeds in one batch, not cherry-picked. Cursor stats only (no ASR): intro = time on line 1, longest = longest later line, rushed = lines under 40 ms/letter, badness = gen_song.py --seeds score (lower is better).

These are the new gen_song.py defaults (2026-12-08). Without CFG, use adv-temp 1: low temperatures stall there. Cursor-only scores: whether the sung words match the lyrics is not measured here.

| seed | length | lyrics end | intro | longest line | rushed | badness |
|---|---|---|---|---|---|---|
| [0](seed0.mp3) | 175 s | 160.6 s | 25.3 s | 8.3 s | 0 | 0.12 |
| [1](seed1.mp3) | 202 s | 200.0 s | 24.6 s | 13.8 s | 0 | 0.22 |
| [2](seed2.mp3) | 171 s | 163.5 s | 19.2 s | 18.6 s | 0 | 0.39 |
| [3](seed3.mp3) | 176 s | 161.0 s | 17.0 s | 5.8 s | 0 | 0.07 |
| [4](seed4.mp3) | 179 s | 169.0 s | 17.6 s | 8.0 s | 0 | 0.11 |
| [5](seed5.mp3) | 191 s | 166.4 s | 20.8 s | 7.7 s | 0 | 0.08 |
| [6](seed6.mp3) | 188 s | 179.8 s | 24.3 s | 10.6 s | 0 | 0.13 |
| [7](seed7.mp3) | 186 s | 185.3 s | 18.9 s | 9.0 s | 0 | 0.12 |

Grid (same prompt, 8 seeds per cell):

| run | adv-temp | mean badness | bad rows | rushed lines | mean longest line | lyrics end |
|---|---|---|---|---|---|---|
| no CFG, 16-row batch | 0.7 | 0.42 | 3/8 | 3 | 19.8 s | 210 s |
| no CFG, 16-row batch | 1 | 0.46 | 3/8 | 7 | 18.2 s | 180 s |
| no CFG, 48-row batch | 0.1 | 2.06 | 8/8 | 51 | 51.3 s | 216 s |
| no CFG, 48-row batch | 0.4 | 1.41 | 4/8 | 42 | 15.0 s | 197 s |
| no CFG, 48-row batch | 0.7 | 1.27 | 5/8 | 35 | 29.1 s | 200 s |
| no CFG, 48-row batch | 1 | 0.58 | 3/8 | 9 | 16.4 s | 173 s |
| no CFG, 48-row batch | 1.3 | 1.42 | 7/8 | 84 | 9.8 s | 120 s |
| no CFG, 48-row batch | 1.6 | 1.69 | 8/8 | 120 | 5.3 s | 80 s |
| cfg 1.5 | 0.1 | 0.09 | 0/8 | 0 | 7.5 s | 168 s |
| cfg 1.5 | 0.4 | 0.16 | 0/8 | 0 | 10.2 s | 173 s |
| cfg 1.5 | 0.7 | 0.13 | 0/8 | 0 | 9.0 s | 166 s |
| cfg 1.5 | 1 | 0.25 | 1/8 | 1 | 12.9 s | 166 s |
| cfg 1.5 | 1.3 | 0.63 | 4/8 | 33 | 10.2 s | 139 s |
| cfg 1.5 | 1.6 | 1.68 | 8/8 | 121 | 5.0 s | 74 s |
| cfg 3 | 0.1 | 0.10 | 0/8 | 0 | 7.1 s | 147 s |
| cfg 3 | 0.4 | 0.14 | 0/8 | 0 | 9.2 s | 151 s |
| cfg 3 | 0.7 | 0.22 | 1/8 | 0 | 10.3 s | 145 s |
| cfg 3 | 1 | 0.12 | 0/8 | 1 | 6.7 s | 140 s |
| cfg 3 | 1.3 | 0.35 | 2/8 | 15 | 8.9 s | 131 s |
| cfg 3 | 1.6 | 1.25 | 6/8 | 86 | 6.2 s | 91 s |
