"""A study of the best MLP, changing one hyperparameter at a time and keeping the rest fixed."""

import torch

from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, image_loaders
from train import get_device
from metrics import confusion_matrix, per_class_accuracy
from plots import plot_confusion
from classification import SEEDS, load_best_config, mean_std, normalization_stats, predict, run_over_seeds, save_results


# ==============================
# Settings
# ==============================
# every value is tried with all other hyperparameters fixed to the best config of train_mlp.py
STUDY_GRID = {
    "depth": [1, 2, 3, 4],
    "width": [128, 256, 512, 1024],
    "activation": ["relu", "tanh", "sigmoid"],
    "dropout": [0, 0.3, 0.5],
    "weight_decay": [0, 1e-4, 1e-3, 1e-2],
    "optimizer": ["sgd", "adam"],
    "lr": [0.1, 0.01, 0.001, 0.0001],
    "momentum": [0, 0.9, 0.95],   # only changes anything when the optimizer is SGD
    "scheduler": ["none", "step", "cosine"],
    "batch_size": [32, 64, 128, 256],   # same epochs for all, so smaller batches get more updates
    "normalize": [True, False],         # standardize with the training mean/std, or only scale to [0, 1]
    "flip": [False, True],              # data augmentation: random horizontal flips of the training images
}


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data
    # ------------------------------
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])

    device = get_device()
    print(f"Using {device} device")

    # ------------------------------
    # 2. Baseline: the best config, trained once and reused in every table
    # ------------------------------
    best_config = load_best_config("results/train_mlp.json")
    # same budget for every run: no early stopping, each run trains all EPOCHS epochs
    # (overrides train_mlp.py's patience that the loaded config brings along)
    best_config["patience"] = None

    print(f"\n====== baseline: {best_config} ======")
    baseline_models, baseline_histories, baseline_train_accs, baseline_test_accs = run_over_seeds(best_config, data, mean, std)

    # ------------------------------
    # 3. Best config: per-class accuracy and confusion matrix (test set, summed over the seeds)
    # ------------------------------
    # every predicted test class of each baseline model, with the preprocessing the models were trained with
    test_mean, test_std = normalization_stats(best_config, mean, std)
    _, _, test_loader = image_loaders(data, best_config["batch_size"], test_mean, test_std)
    baseline_test_preds = [predict(model, test_loader) for model in baseline_models]   # one (N,) tensor per seed

    test_labels = data["test"]["labels"]
    confusion = sum(confusion_matrix(preds, test_labels) for preds in baseline_test_preds)   # (10, 10) counts
    per_class = torch.stack([per_class_accuracy(preds, test_labels) for preds in baseline_test_preds])   # (n_seeds, 10)

    print(f"\n{'class':>12} | per-class test accuracy")
    for i, name in enumerate(CLASSES):
        print(f"{name:>12} | {mean_std(per_class[:, i].tolist())}")

    plot_confusion(confusion, CLASSES, "figures/mlp_hyperparameters_confusion.png")
    print("Saved figures/mlp_hyperparameters_confusion.png")

    # ------------------------------
    # 4. One hyperparameter at a time
    # ------------------------------
    study_results = {}
    for hyperparameter, values in STUDY_GRID.items():
        print(f"\n====== study: {hyperparameter} ======")
        rows = []
        for value in values:
            if value == best_config[hyperparameter]:
                histories, train_accs, test_accs = baseline_histories, baseline_train_accs, baseline_test_accs   # already trained
            else:
                trial = dict(best_config)   # a copy of the best config ...
                trial[hyperparameter] = value    # ... with only this hyperparameter changed
                _, histories, train_accs, test_accs = run_over_seeds(trial, data, mean, std)

            rows.append({
                "value": value,
                "train_accs": train_accs,
                "val_accs": [max(history["val_score"]) for history in histories],   # one per seed
                "test_accs": test_accs,
                "best_epochs": [history["best_epoch"] for history in histories],
            })
        study_results[hyperparameter] = rows

        # table for this hyperparameter, "(best)" marks the value in best_config
        print(f"\n{hyperparameter:>15} | {'train acc':^15} | {'val acc':^15} | {'test acc':^15} | best epochs")
        for row in rows:
            mark = "(best)" if row["value"] == best_config[hyperparameter] else ""
            print(f"{str(row['value']):>8} {mark:<6} | {mean_std(row['train_accs'])} | {mean_std(row['val_accs'])} | "
                  f"{mean_std(row['test_accs'])} | {row['best_epochs']}")

    # ------------------------------
    # 5. Save everything, so the tables can be rebuilt without training again
    # ------------------------------
    results = {
        "best_config": best_config,
        "seeds": list(SEEDS),
        "per_class_test_accs": {name: per_class[:, i].tolist() for i, name in enumerate(CLASSES)},
        "confusion_matrix": confusion.tolist(),   # rows: true class, columns: predicted class, summed over seeds
        "study": study_results,
    }
    save_results(results, "results/mlp_hyperparameters.json")


if __name__ == "__main__":
    main()
