"""From MLPs to CNNs. A small CNN tuned and trained with the MLP's protocol, compared with the
linear baseline and the MLP, then the shift and permutation experiments of mlp_inductive_bias.py repeated
with the CNN.
The shift experiment also trains the same CNN with circular padding, which wraps around like the shift.

Only the CNN is trained here. The linear and MLP results are loaded from results/train_linear.json,
results/train_mlp.json and results/mlp_inductive_bias.json, so run train_linear.py,
train_mlp.py and mlp_inductive_bias.py first.
"""

import json

import torch

from load_data import load_coco_dominant10, CLASSES, SPLITS
from data import channel_stats
from train import get_device
from plots import plot_history, plot_images, plot_shift
from models import LinearClassifier, MLP, CNN
from classification import (MIN_PASS_GAIN, SEEDS, load_best_config, mean_std, permute_pixels, run, run_over_seeds, save_results,
                   shifted_test_accuracy)
from experiments.mlp_inductive_bias import SHIFTS, PERMUTATION_SEED   # the exact shifts and pixel shuffle

# ==============================
# Settings
# ==============================
# same search as the MLP in train_mlp.py, with the same training options
SEARCH_GRID_CNN = {
    "optimizer": ["sgd", "adam"],
    "lr": [0.1, 0.01, 0.001, 0.0001],
    "scheduler": ["none", "step", "cosine"],
    "momentum": [0, 0.9, 0.95],
    "weight_decay": [0, 1e-4, 1e-3],
    "depth": [2, 3, 4],          # conv blocks, each halves H and W
    "width": [16, 32, 64],       # channels per block; wider would pass the MLP's parameter count
    "dropout": [0, 0.1, 0.3],    # smaller than the MLP's: far fewer parameters, so less need to regularize
    "activation": ["relu", "tanh", "sigmoid"],
}


# ==============================
# Helpers
# ==============================
def count_parameters(model):
    """Return the number of trainable weights and biases in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def filters_to_images(weights):
    """Return first-layer conv filters (n_filters, 3, k, k) as images (n_filters, k, k, 3) for imshow.

    Same scaling as weights_to_images in mlp_inductive_bias.py: each filter on its own, zero weight is middle grey.
    """
    images = []
    for kernel in weights.detach().cpu():     # kernel: (3, k, k), one filter over the RGB channels
        image = kernel.permute(1, 2, 0)       # (k, k, 3): imshow wants (height, width, channels)
        image = image / image.abs().max()     # now between -1 and 1
        image = 0.5 + 0.5 * image             # now between 0 and 1, with zero weight at 0.5 (grey)
        images.append(image)
    return torch.stack(images)


def load_results(path):
    """Return the whole JSON file at path, saved by an earlier question."""
    with open(path) as f:
        return json.load(f)


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data and earlier results
    # ------------------------------
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    N, C, H, W = data["train"]["images"].shape

    device = get_device()
    print(f"Using {device} device")

    linear_results = load_results("results/train_linear.json")
    mlp_results = load_results("results/train_mlp.json")
    bias_results = load_results("results/mlp_inductive_bias.json")

    # ------------------------------
    # 2. CNN config: the start of the search
    # ------------------------------
    # start: the best MLP settings, a first guess for depth and width (they mean something else in a CNN),
    # and no dropout, as the MLP started
    mlp_config = load_best_config("results/train_mlp.json")
    cnn_config = {
        "model": "cnn",
        "batch_size": mlp_config["batch_size"],
        "normalize": mlp_config["normalize"],
        # no flips, as for the MLP in mlp_inductive_bias.py: a flipped permuted image is not the permuted flipped image
        "flip": False,
        "patience": mlp_config["patience"],
        "optimizer": mlp_config["optimizer"],
        "lr": mlp_config["lr"],
        "scheduler": mlp_config["scheduler"],
        "momentum": mlp_config["momentum"],
        "weight_decay": mlp_config["weight_decay"],
        "depth": 2,     # first value of SEARCH_GRID_CNN: conv blocks, 64x64 -> 32 -> 16
        "width": 16,    # first value of SEARCH_GRID_CNN: channels in every block
        "dropout": 0,   # as the MLP started; the MLP's value may not be in SEARCH_GRID_CNN
        "activation": mlp_config["activation"],
    }

    # parameter counts, to keep the CNN no larger than the MLP (fresh models: the count does not depend on training)
    n_params = {
        "linear": count_parameters(LinearClassifier(C * H * W, len(CLASSES))),
        "mlp": count_parameters(MLP(C * H * W, len(CLASSES), mlp_config["depth"], mlp_config["width"],
                                    mlp_config["activation"], mlp_config["dropout"])),
    }

    # ------------------------------
    # 2b. Search, one parameter at a time, as for the MLP in train_mlp.py (seed 0, validation only)
    # ------------------------------
    # pass 1: only the CNN parameters, the MLP training settings stay fixed (3 + 3 + 3 + 3 = 12 runs)
    # later passes: every parameter again, starting from the result of the pass before (27 runs each);
    # optimizer comes before lr, because a good lr for Adam is far from a good lr for SGD
    first_pass = ["depth", "width", "dropout", "activation"]
    later_passes = ["optimizer", "lr", "scheduler", "momentum", "weight_decay", "depth", "width", "dropout",
                    "activation"]

    _, history = run(cnn_config, 0, data, mean, std)
    config_val_acc = max(history["val_score"])   # val accuracy of the start config, the score pass 1 must beat
    print(f"start config: best val accuracy {config_val_acc:.4f}")

    # pass 1 searches only the model hyperparameters, so the stop check starts at pass 2, the first pass
    # over all of them. From then on, a pass that raises the val accuracy by MIN_PASS_GAIN or less ends
    # the search (see classification.py)
    pass_number, hyperparameters = 1, first_pass
    while True:
        print(f"\n====== CNN search pass {pass_number} ======")
        val_acc_before_pass = config_val_acc
        for hyperparameter in hyperparameters:
            best_value = cnn_config[hyperparameter]
            best_val_acc = -1
            for value in SEARCH_GRID_CNN[hyperparameter]:
                trial = dict(cnn_config)   # a copy of the best settings so far ...
                trial[hyperparameter] = value    # ... with only this hyperparameter changed

                # a CNN with more parameters than the best MLP could win by size alone, so it is skipped
                trial_params = count_parameters(CNN(C, len(CLASSES), trial["depth"], trial["width"],
                                                    trial["activation"], trial["dropout"]))
                if trial_params > n_params["mlp"]:
                    print(f"{hyperparameter} = {value}: skipped, {trial_params:,} parameters > MLP")
                    continue

                _, history = run(trial, 0, data, mean, std)
                val_acc = max(history["val_score"])   # val accuracy of the best epoch
                print(f"{hyperparameter} = {value}: best val accuracy {val_acc:.4f} (epoch {history['best_epoch']})")
                if val_acc > best_val_acc:   # strict >, so on a tie the earlier value is kept
                    best_val_acc = val_acc
                    best_value = value
            cnn_config[hyperparameter] = best_value   # fix the winner before moving to the next hyperparameter
            config_val_acc = best_val_acc
            print(f"-> keep {hyperparameter} = {best_value}")

        gain = config_val_acc - val_acc_before_pass
        print(f"pass {pass_number} raised the best val accuracy by {gain:.4f}")
        if pass_number >= 2 and gain <= MIN_PASS_GAIN:
            break
        pass_number, hyperparameters = pass_number + 1, later_passes

    print(f"\nbest CNN config after {pass_number} passes: {cnn_config}  (val accuracy {config_val_acc:.4f})")

    # ------------------------------
    # 3. Train the CNN over seeds and compare test accuracies
    # ------------------------------
    print("\n====== training the CNN ======")
    cnn_models, cnn_histories, cnn_train_accs, cnn_test_accs = run_over_seeds(cnn_config, data, mean, std)
    n_params["cnn"] = count_parameters(cnn_models[0])

    plot_history(cnn_histories, "figures/train_cnn_curves.png")
    print("Saved figures/train_cnn_curves_seeds.png and figures/train_cnn_curves_mean.png")

    print(f"\ntest accuracy over seeds {SEEDS}")
    print(f"linear: {mean_std(linear_results['test_accs'])}   ({n_params['linear']:,} parameters)")
    print(f"MLP:    {mean_std(mlp_results['test_accs'])}   ({n_params['mlp']:,} parameters)")
    print(f"CNN:    {mean_std(cnn_test_accs)}   ({n_params['cnn']:,} parameters)")
    print(f"CNN train accuracy: {mean_std(cnn_train_accs)}")

    # first-layer filters of seed 0, each a 3x3 RGB patch
    cnn_images = filters_to_images(cnn_models[0].network[0].weight)   # (width, 3, 3, 3)
    plot_images(cnn_images, None, "figures/train_cnn_filters.png", n_cols=16)   # 3x3 filters, too small for titles
    print("Saved figures/train_cnn_filters.png")

    # ------------------------------
    # 4. The same CNN with circular padding, which wraps the image around like the torch.roll shift
    # ------------------------------
    print("\n====== training the CNN with circular padding ======")
    circular_config = dict(cnn_config, padding_mode="circular")   # every other setting as in the searched CNN
    circular_models, _, _, circular_test_accs = run_over_seeds(circular_config, data, mean, std)
    print(f"\ntest accuracy over seeds {SEEDS}")
    print(f"CNN, zero padding:     {mean_std(cnn_test_accs)}")
    print(f"CNN, circular padding: {mean_std(circular_test_accs)}")

    # ------------------------------
    # 5. The trained CNNs on shifted test images
    # ------------------------------
    print("\n====== CNNs on test images shifted to the right (MLP for comparison) ======")
    shift_accs = []            # shift_accs[s][i]: accuracy at SHIFTS[s] of the model trained with SEEDS[i]
    circular_shift_accs = []   # the same for the circular-padding CNN
    for s, shift in enumerate(SHIFTS):
        accs = [shifted_test_accuracy(model, cnn_config, data, mean, std, shift) for model in cnn_models]
        circular_accs = [shifted_test_accuracy(model, circular_config, data, mean, std, shift) for model in circular_models]
        shift_accs.append(accs)
        circular_shift_accs.append(circular_accs)
        mlp_accs = bias_results["shift_test_accs"][s]
        print(f"shift {shift} pixels: MLP {mean_std(mlp_accs)}   CNN zero {mean_std(accs)}   "
              f"CNN circular {mean_std(circular_accs)}")

    plot_shift(SHIFTS, {"mlp": bias_results["shift_test_accs"], "cnn": shift_accs, "cnn_circular": circular_shift_accs},
               "figures/train_cnn_shift.png")
    print("Saved figures/train_cnn_shift.png and figures/train_cnn_shift_change.png")

    # ------------------------------
    # 6. Permuted pixels: the MLP's permutation for every split, the CNN retrained from scratch
    # ------------------------------
    generator = torch.Generator().manual_seed(PERMUTATION_SEED)
    permutation = torch.randperm(H * W, generator=generator)   # same seed and size, so the same shuffle as for the MLP

    permuted_data = {}
    for split in SPLITS:
        permuted_data[split] = {
            "images": permute_pixels(data[split]["images"], permutation),
            "labels": data[split]["labels"],   # the labels do not change
        }

    print("\n====== CNN on permuted pixels, retrained from scratch ======")
    _, _, permuted_train_accs, permuted_test_accs = run_over_seeds(cnn_config, permuted_data, mean, std)

    print(f"\ntest accuracy over seeds {SEEDS}, normal -> permuted pixels")
    print(f"MLP: {mean_std(bias_results['mlp_test_accs'])} -> {mean_std(bias_results['permuted_test_accs'])}")
    print(f"CNN: {mean_std(cnn_test_accs)} -> {mean_std(permuted_test_accs)}")
    print(f"CNN permuted train accuracy: {mean_std(permuted_train_accs)}")

    # ------------------------------
    # 7. Save everything
    # ------------------------------
    results = {
        "cnn_config": cnn_config,
        "seeds": list(SEEDS),
        "n_params": n_params,
        "cnn_train_accs": cnn_train_accs,
        "cnn_test_accs": cnn_test_accs,
        "shifts": list(SHIFTS),
        "shift_test_accs": shift_accs,   # one list per shift, one accuracy per seed
        "circular_test_accs": circular_test_accs,               # one per seed
        "circular_shift_test_accs": circular_shift_accs,        # one list per shift, one accuracy per seed
        "permutation_seed": PERMUTATION_SEED,
        "permuted_train_accs": permuted_train_accs,   # one per seed
        "permuted_test_accs": permuted_test_accs,     # one per seed
    }
    save_results(results, "results/train_cnn.json")


if __name__ == "__main__":
    main()
