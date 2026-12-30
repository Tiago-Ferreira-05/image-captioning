"""An MLP with configurable depth, width, activation and dropout, tuned on the validation set."""

from load_data import load_coco_dominant10
from data import channel_stats
from train import get_device
from plots import plot_history
from classification import MIN_PASS_GAIN, PATIENCE, SEEDS, load_best_config, mean_std, run, run_over_seeds, save_results


# ==============================
# Settings
# ==============================
SEARCH_GRID_MLP = {
    "optimizer": ["sgd", "adam"],
    "lr": [0.1, 0.01, 0.001, 0.0001],
    "scheduler": ["none", "step", "cosine"],
    "momentum": [0, 0.9, 0.95],
    "weight_decay": [0, 1e-4, 1e-3],
    "depth": [1, 2, 3],
    "width": [128, 256, 512, 1024],
    "dropout": [0, 0.3, 0.5],
    "activation": ["relu", "tanh", "sigmoid"],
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
    # 2. Search, one parameter at a time (seed 0, validation only)
    # ------------------------------
    # start: the linear baseline's best settings and a first guess for the MLP
    config = load_best_config("results/train_linear.json")
    config["model"] = "mlp"
    config["patience"] = PATIENCE   # early stopping (the linear baseline trained every run for all EPOCHS)
    config["depth"] = 1
    config["width"] = 512
    config["dropout"] = 0
    config["activation"] = "relu"

    # pass 1: only the MLP parameters, the linear baseline's settings stay fixed (3 + 4 + 3 + 3 = 13 runs)
    # later passes: every parameter again, starting from the result of the pass before (28 runs each);
    # optimizer comes before lr, because a good lr for Adam is far from a good lr for SGD
    first_pass = ["depth", "width", "dropout", "activation"]
    later_passes = ["optimizer", "lr", "scheduler", "momentum", "weight_decay", "depth", "width", "dropout",
                    "activation"]

    _, history = run(config, 0, data, mean, std)
    config_val_acc = max(history["val_score"])   # val accuracy of the start config
    print(f"start config: best val accuracy {config_val_acc:.4f}")

    # pass 1 searches only the model hyperparameters, so the stop check starts at pass 2, the first pass
    # over all of them. From then on, a pass that raises the val accuracy by MIN_PASS_GAIN or less ends
    # the search (see classification.py)
    pass_number, hyperparameters = 1, first_pass
    while True:
        print(f"\n====== search pass {pass_number} ======")
        val_acc_before_pass = config_val_acc
        for hyperparameter in hyperparameters:
            best_value = None
            best_val_acc = -1
            for value in SEARCH_GRID_MLP[hyperparameter]:
                trial = dict(config)   # a copy of the best settings so far ...
                trial[hyperparameter] = value    # ... with only this hyperparameter changed
                _, history = run(trial, 0, data, mean, std)
                val_acc = max(history["val_score"])   # val accuracy of the best epoch
                print(f"{hyperparameter} = {value}: best val accuracy {val_acc:.4f} (epoch {history['best_epoch']})")
                if val_acc > best_val_acc:   # strict >, so on a tie the earlier value is kept
                    best_val_acc = val_acc
                    best_value = value
            config[hyperparameter] = best_value   # fix the winner before moving to the next hyperparameter
            config_val_acc = best_val_acc         # config is now exactly the winning trial
            print(f"-> keep {hyperparameter} = {best_value}")

        gain = config_val_acc - val_acc_before_pass
        print(f"pass {pass_number} raised the best val accuracy by {gain:.4f}")
        if pass_number >= 2 and gain <= MIN_PASS_GAIN:
            break
        pass_number, hyperparameters = pass_number + 1, later_passes

    best_config = config
    print(f"\nbest config after {pass_number} passes: {best_config}  (val accuracy {config_val_acc:.4f})")

    # ------------------------------
    # 3. Best config over seeds
    # ------------------------------
    _, training_histories, train_accs, test_accs = run_over_seeds(best_config, data, mean, std)

    # ------------------------------
    # 4. Plot and summary
    # ------------------------------
    plot_history(training_histories, "figures/train_mlp_curves.png")
    print("\nSaved figures/train_mlp_curves_seeds.png and figures/train_mlp_curves_mean.png")

    print(f"train accuracy over seeds {SEEDS}: {mean_std(train_accs)}")
    print(f"test accuracy over seeds {SEEDS}: {mean_std(test_accs)}")

    # save the result, so later questions can load the config and compare test accuracies
    results = {
        "best_config": best_config,
        "seeds": list(SEEDS),
        "train_accs": train_accs,
        "test_accs": test_accs,
    }
    save_results(results, "results/train_mlp.json")


if __name__ == "__main__":
    main()
