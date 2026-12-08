# Earlier listening milestones (archived 2026-12-08)

These pages were in the README's Listen section before the cfg 1.5 / adv-temp 0.4 page replaced them. The sample folders stay
in place under `samples/`, so the players below still work.

| milestone | what | page |
|---|---|---|
| **s1 20k** (2026-11-09) | 16 held-out real songs, whole song (172–281 s) from the text prompt only, CFG 3 | [▶ player](https://raw.githack.com/xiaol/LiuBai-RWKV/main/samples/song_s1_20k_20261109/player.html) · [table](../../samples/song_s1_20k_20261109/README.md) |
| MSVAE flow expert, 20k (2026-11-05) | 24 s continuations, MSVAE vs the earlier own-VAE run | [folder](../../samples/msvae_full1_20k_vs_prod1_20261105/) |
| MSVAE flow expert, 5k (2026-11-04) | 24 s continuations, MSVAE vs own VAE | [folder](../../samples/msvae_full1_5k_vs_prod1_20261104/) |
| prod1 3B vs 208M (2026-11-03) | own-VAE flow model at two sizes | [folder](../../samples/prod1_3b_vs_208m_20261103/) |
| v5 decode (2026-10-28) | own-VAE decoder | [folder](../../samples/v5_decode_20261028/) |
| cursor CFG (2026-10-26) | cursor LM at several CFG scales, own vs swapped lyrics | [folder](../../samples/cursor_cfg_20261026/) |
| R3.1, YuE2 tokens (2026-09-20) | archived pipeline ([README](README_2026-09_yue2_tokens.md)), with G3 in `samples/g3_s2/` | [▶ player](https://htmlpreview.github.io/?https://github.com/xiaol/LiuBai-RWKV/blob/main/samples/player.html) |

**What you heard at s1 20k:** the songs were full-length and sounded like music in the right language and register. Lyric
adherence was not there yet. Qwen3-ASR letter CER against the given lyrics was 1.18 on average (median 1.06; > 1 means
insertions). The same scorer gave 0.51 on the real songs' own latents, and the error grew later in the song (thirds
0.95 / 1.23 / 1.38).
