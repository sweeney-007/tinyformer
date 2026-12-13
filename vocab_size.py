"""Vocabulary-size experiment: what does BPE vocabulary size do to a tiny model?

Same corpus (3 MB of Python standard-library code), same model (`tiny` preset:
4 layers, width 128, 128-token context), same number of steps and tokens per step.
Only the BPE vocabulary changes: 1K, 2K, 4K, 8K, 16K. Compared on validation
bits per character, which does not depend on the tokenizer.

    for v in 1024 2048 4096 8192 16384; do
      python prepare.py --input data/pycode_bpe/input.txt --out data/vocab_bpe_$((v/1024))k --vocab-size $v
    done
    python experiments.py --suite tokenizer --runs-dir runs/vocab --iters 2000 --seeds 1 2 3 \\
      --data data/vocab_bpe_1k data/vocab_bpe_2k data/vocab_bpe_4k data/vocab_bpe_8k data/vocab_bpe_16k
    python vocab_size.py

Writes docs/results/vocab_size.md, vocab_size.json and vocab_size.png.
"""

import argparse
import csv
import glob
import json
import math
import os

import torch

SIZES = ["1k", "2k", "4k", "8k", "16k"]


def mean_std(xs):
    m = sum(xs) / len(xs)
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, s


def read_log(run_dir):
    with open(os.path.join(run_dir, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    return [{k: float(v) for k, v in r.items()} for r in rows]


def corpus_stats(data_dir):
    """Tokens per character, and how many vocabulary entries are rare in training."""
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    ids = torch.load(os.path.join(data_dir, "train.pt")).long()
    counts = torch.bincount(ids, minlength=meta["vocab_size"])
    return {
        "vocab_size": meta["vocab_size"],
        "train_tokens": meta["train_tokens"],
        "chars_per_token": meta["val_chars"] / meta["val_tokens"],
        "rare_under_10": int((counts < 10).sum()),
        "median_count": int(counts.float().median()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs/vocab/tokenizer")
    ap.add_argument("--data-prefix", default="data/vocab_bpe_")
    ap.add_argument("--out", default="docs/results")
    args = ap.parse_args()

    rows = []
    for size in SIZES:
        dirs = sorted(glob.glob(os.path.join(args.runs, f"vocab_bpe_{size}_s*")))
        dirs = [d for d in dirs if os.path.exists(os.path.join(d, "result.json"))]
        if not dirs:
            continue
        results = [json.load(open(os.path.join(d, "result.json"))) for d in dirs]
        logs = [read_log(d) for d in dirs]
        cfg = results[0]["config"]
        stats = corpus_stats(args.data_prefix + size)
        emb = cfg["vocab_size"] * cfg["n_embd"] + cfg["block_size"] * cfg["n_embd"]  # token + position tables
        best = mean_std([r["best_val_bpc"] for r in results])
        final = mean_std([lg[-1]["val_bpc"] for lg in logs])
        gap = mean_std([lg[-1]["val_loss"] - lg[-1]["train_loss"] for lg in logs])
        best_iter = [min(lg, key=lambda r: r["val_bpc"])["iter"] for lg in logs]
        tokens_seen = results[0]["iters"] * 32 * cfg["block_size"]  # tiny preset: batch 32
        rows.append({
            "size": size, **stats, "seeds": len(results),
            "params": results[0]["params"], "embedding_params": emb,
            "non_embedding_params": results[0]["params"] - emb,
            "best_bpc": best[0], "best_bpc_std": best[1],
            "final_bpc": final[0], "final_bpc_std": final[1],
            "final_gap_nats": gap[0], "best_iter_mean": sum(best_iter) / len(best_iter),
            "epochs": tokens_seen / stats["train_tokens"],
            "context_chars": cfg["block_size"] * stats["chars_per_token"],
            "seconds": sum(r["seconds"] for r in results) / len(results),
            "curve": [(r["iter"], sum(lg[i]["val_bpc"] for lg in logs) / len(logs))
                      for i, r in enumerate(logs[0])],
        })

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "vocab_size.json"), "w") as f:
        json.dump(rows, f, indent=1)
    write_table(rows, args)
    plot(rows, args)


def write_table(rows, args):
    base = next(r for r in rows if r["size"] == "2k")
    lines = [
        "# Vocabulary size",
        "",
        f"`tiny` model (4 layers, width 128, 128-token context), 2,000 steps of 4,096 tokens, "
        f"{rows[0]['seeds']} seeds. Validation bits per character: best checkpoint and last step. "
        "Lower is better. Δ is compared with 2K, the default.",
        "",
        "| Vocabulary | Best bits/char | Δ | Last step | Chars per token | Context (chars) | "
        "Epochs | Embedding share | Rare tokens (<10 uses) | Time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['size'].upper()} | {r['best_bpc']:.3f} ± {r['best_bpc_std']:.3f} | "
            f"{r['best_bpc'] - base['best_bpc']:+.3f} | {r['final_bpc']:.3f} | {r['chars_per_token']:.2f} | "
            f"{r['context_chars']:.0f} | {r['epochs']:.1f} | {r['embedding_params'] / r['params']:.0%} | "
            f"{r['rare_under_10']:,} of {r['vocab_size']:,} | {r['seconds']:.0f} |")
    lines += [
        "",
        f"Non-embedding parameters are the same for every size ({rows[0]['non_embedding_params'] / 1e6:.2f}M). "
        "Embedding share counts the token and position tables (the output layer is tied to the token table).",
    ]
    path = os.path.join(args.out, "vocab_size.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {path}")


def plot(rows, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    v = [r["vocab_size"] for r in rows]
    a.errorbar(v, [r["best_bpc"] for r in rows], yerr=[r["best_bpc_std"] for r in rows],
               marker="o", capsize=3, label="best checkpoint")
    if any(abs(r["final_bpc"] - r["best_bpc"]) > 1e-3 for r in rows):  # only when they differ
        a.plot(v, [r["final_bpc"] for r in rows], "--", marker="s", ms=4, label="last step")
        a.legend(fontsize=8)
    a.set_xscale("log", base=2)
    a.set_xticks(v, [r["size"].upper() for r in rows])
    a.set_xlabel("BPE vocabulary size")
    a.set_ylabel("validation bits per character")
    a.set_title("Bits per character by vocabulary size")
    a.grid(alpha=0.3)
    for r in rows:
        its, bpc = zip(*r["curve"][1:])          # skip step 0 (untrained)
        b.plot(its, bpc, label=r["size"].upper())
    b.set_xlabel("training step")
    b.set_ylabel("validation bits per character")
    b.set_title(f"Validation curves (mean of {rows[0]['seeds']} seeds)")
    b.grid(alpha=0.3)
    b.legend(fontsize=8, title="vocabulary")
    fig.tight_layout()
    path = os.path.join(args.out, "vocab_size.png")
    fig.savefig(path, dpi=130)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
