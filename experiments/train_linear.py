"""Data statistics and a linear baseline (multinomial logistic regression) trained with SGD."""

import torch

from load_data import load_coco_dominant10, CLASSES, SPLITS
from data import channel_stats
from train import get_device
from plots import plot_history
from classification import BATCH_SIZE, SEEDS, mean_std, run, run_over_seeds, save_results


# ==============================
# Settings
# ==============================
# search: every combination is tried (4 * 3 * 3 * 3 = 108 runs), optimizer fixed to SGD
SEARCH_GRID = {
    "lr": [0.1, 0.01, 0.001, 0.0001],
    "scheduler": ["none", "step", "cosine"],
    "momentum": [0, 0.9, 0.95],
    "weight_decay": [0, 1e-4, 1e-3],
}


# ==============================
# Helpers
# ==============================
def report_data_stats(data, mean, std):
    """
    Description: prints the dataset statistics

    data is the dictionary returned by the function load_coco_dominant10()
    mean, std per-channel
    """

    # a dict with 3 keys, each with a tensor containing class info of their labels in its idxs
    counts = {i: torch.bincount(data[i]["labels"], minlength=len(CLASSES)) for i in SPLITS}

    print("====== split sizes and class distribution ======")
    print(f"{'class':<12}" + "".join(f"{i:>12}" for i in SPLITS))
    for (idx, name) in enumerate(CLASSES):

        # counts[i][...] is a tensor, so we need .item() at the end
        print(f"{name:<12}" + "".join(f"{counts[i][idx].item():>12d}" for i in SPLITS))

    # total for each split
    print(f"{'total':<12}" + "".join(f"{counts[i].sum().item():>12d}" for i in SPLITS) )

    print("\n====== normalization statistics for the training set ======")
    for (i, channel) in enumerate(("R", "G", "B")):
        print(f"{channel}: mean = {mean[i].item():.4f}    std = {std[i].item():.4f}")


def all_configs():
    """Return every combination of SEARCH_GRID as a list of dicts (4 * 3 * 3 * 3 = 108)."""
    configs = []
    for lr in SEARCH_GRID["lr"]:
        for scheduler in SEARCH_GRID["scheduler"]:
            for momentum in SEARCH_GRID["momentum"]:
                for weight_decay in SEARCH_GRID["weight_decay"]:
                    configs.append({"model": "linear", "optimizer": "sgd", "lr": lr, "scheduler": scheduler,
                                    "momentum": momentum, "weight_decay": weight_decay,
                                    "batch_size": BATCH_SIZE, "normalize": True, "flip": False,
                                    "patience": None})   # full curves for every seed
    return configs


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data
    # ------------------------------
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    report_data_stats(data, mean, std)

    device = get_device()
    print(f"Using {device} device")

    # ------------------------------
    # 2. Search (seed 0, validation only)
    # ------------------------------
    print(f"\n====== search: {len(all_configs())} configs ======")
    best_config = None
    best_val_acc = -1

    for config in all_configs():
        model, history = run(config, 0, data, mean, std)
        val_acc = max(history["val_score"])   # val accuracy of the best epoch, the one train() restored
        print(f"{config}  best val accuracy {val_acc:.4f} (epoch {history['best_epoch']})")
        if val_acc > best_val_acc:   # strict >, so on a tie the earlier config is kept
            best_val_acc = val_acc
            best_config = config
    print(f"best config: {best_config}  (val accuracy {best_val_acc:.4f})")

    # ------------------------------
    # 3. Best config over seeds
    # ------------------------------
    _, training_histories, train_accs, test_accs = run_over_seeds(best_config, data, mean, std)   # _: the models, not needed here

    # ------------------------------
    # 4. Plot and summary
    # ------------------------------
    plot_history(training_histories, "figures/train_linear_curves.png")
    print("\nSaved figures/train_linear_curves_seeds.png and figures/train_linear_curves_mean.png")

    print(f"train accuracy over seeds {SEEDS}: {mean_std(train_accs)}")
    print(f"test accuracy over seeds {SEEDS}: {mean_std(test_accs)}")

    # save the result, so later questions can load the config and compare test accuracies
    results = {
        "best_config": best_config,
        "seeds": list(SEEDS),
        "train_accs": train_accs,
        "test_accs": test_accs,
    }
    save_results(results, "results/train_linear.json")


if __name__ == "__main__":
    main()
