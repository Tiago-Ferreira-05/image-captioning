"""Text preprocessing: vocabulary size, <unk> fraction in the validation captions for a few
frequency thresholds, and the distribution of caption lengths."""

import torch

from load_data import load_coco_dominant10
from classification import save_results
from plots import plot_lengths
from captioning import MIN_COUNT, UNK_ID, build_vocab, encode, tokenize


# ==============================
# Settings
# ==============================
THRESHOLDS = [1, 2, 3, 5, 10]   # min_count values compared, to choose MIN_COUNT in captioning.py


# ==============================
# Helpers
# ==============================
def unk_fraction(captions, word_to_id):
    """Return the fraction of tokens in captions (list of lists of strings) that become <unk>.

    <bos> and <eos> are not counted, since every caption has them and they are not words.
    """
    n_unk = 0
    n_tokens = 0
    for image_captions in captions:
        for caption in image_captions:
            ids = encode(caption, word_to_id)[1:-1]   # drop <bos> and <eos>
            n_unk += ids.count(UNK_ID)
            n_tokens += len(ids)
    return n_unk / n_tokens


def caption_lengths(captions):
    """Return the number of tokens of every caption (punctuation included, no <bos>/<eos>), shape (N*5,)."""
    return torch.tensor([len(tokenize(caption)) for image_captions in captions for caption in image_captions])



# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data
    # ------------------------------
    data = load_coco_dominant10()
    train_captions = data["train"]["captions"]
    val_captions = data["validation"]["captions"]

    # ------------------------------
    # 2. Frequency threshold: vocabulary size and validation <unk> fraction (vocabulary from train only)
    # ------------------------------
    print("====== frequency threshold ======")
    print(f"{'min_count':>9} | {'vocabulary size':>15} | {'val <unk> fraction':>18}")
    threshold_rows = []
    for min_count in THRESHOLDS:
        word_to_id, id_to_word = build_vocab(train_captions, min_count)
        fraction = unk_fraction(val_captions, word_to_id)
        print(f"{min_count:>9} | {len(id_to_word):>15} | {fraction:>18.4f}")
        threshold_rows.append({"min_count": min_count, "vocab_size": len(id_to_word), "val_unk_fraction": fraction})

    # ------------------------------
    # 3. The chosen threshold
    # ------------------------------
    word_to_id, id_to_word = build_vocab(train_captions, MIN_COUNT)
    val_unk = unk_fraction(val_captions, word_to_id)
    print(f"\nMIN_COUNT = {MIN_COUNT}: vocabulary size {len(id_to_word)} (4 special tokens included), "
          f"val <unk> fraction {val_unk:.4f}")

    # ------------------------------
    # 4. Caption lengths (training captions)
    # ------------------------------
    lengths = caption_lengths(train_captions)
    length_stats = {
        "mean": lengths.float().mean().item(),
        "median": lengths.median().item(),
        "p95": torch.quantile(lengths.float(), 0.95).item(),   # 95% of the captions are at most this long
        "max": lengths.max().item(),
        "fraction_at_most_15": (lengths <= 15).float().mean().item(),
    }
    print(f"\ntraining caption lengths: mean {length_stats['mean']:.2f}, median {length_stats['median']}, "
          f"95th percentile {length_stats['p95']:.0f}, max {length_stats['max']}, "
          f"at most 15 tokens {length_stats['fraction_at_most_15']:.4f}")

    plot_lengths(lengths, "figures/caption_statistics_lengths.png")
    print("Saved figures/caption_statistics_lengths.png")

    # ------------------------------
    # 5. Save
    # ------------------------------
    results = {
        "min_count": MIN_COUNT,
        "vocab_size": len(id_to_word),
        "val_unk_fraction": val_unk,
        "thresholds": threshold_rows,
        "train_lengths": length_stats,
        "train_length_counts": torch.bincount(lengths).tolist(),   # index k: captions with k tokens
    }
    save_results(results, "results/caption_statistics.json")


if __name__ == "__main__":
    main()
