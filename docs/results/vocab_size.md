# Vocabulary size

`tiny` model (4 layers, width 128, 128-token context), 2,000 steps of 4,096 tokens, 3 seeds. Validation bits per character: best checkpoint and last step. Lower is better. Δ is compared with 2K, the default.

| Vocabulary | Best bits/char | Δ | Last step | Chars per token | Context (chars) | Epochs | Embedding share | Rare tokens (<10 uses) | Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1K | 1.768 ± 0.003 | +0.098 | 1.768 | 2.73 | 349 | 8.4 | 16% | 167 of 1,024 | 469 |
| 2K | 1.670 ± 0.002 | +0.000 | 1.670 | 3.16 | 404 | 9.9 | 26% | 196 of 2,048 | 471 |
| 4K | 1.633 ± 0.005 | -0.037 | 1.633 | 3.53 | 452 | 11.2 | 41% | 411 of 4,096 | 491 |
| 8K | 1.604 ± 0.007 | -0.065 | 1.604 | 3.81 | 488 | 12.2 | 57% | 2,324 of 8,192 | 552 |
| 16K | 1.637 ± 0.002 | -0.033 | 1.637 | 4.00 | 512 | 12.8 | 73% | 11,664 of 16,384 | 687 |

Non-embedding parameters are the same for every size (0.79M). Embedding share counts the token and position tables (the output layer is tied to the token table).
