"""Inductive biases of MLPs. First-layer weights as images, shifted test images, and permuted pixels."""

import torch

from load_data import load_coco_dominant10, CLASSES, SPLITS
from data import channel_stats
from train import get_device
from plots import TEXT_WIDTH, plot_images
from classification import (SEEDS, load_best_config, mean_std, permute_pixels, run, run_over_seeds, save_results,
                   shifted_test_accuracy)

# ==============================
# Settings
# ==============================
N_UNITS = 16   # how many MLP hidden units to show as images
SHIFTS = range(0, 9)    # move the test images 0, 1, ..., 8 pixels to the right
PERMUTATION_SEED = 0    # fixes which pixel shuffle is used, so every run uses the same one

# ==============================
# Helpers
# ==============================
def weights_to_images(weights):
    """Return first-layer weights (n_units, 3*64*64) as images (n_units, 64, 64, 3) for imshow.

    Each image is scaled on its own. A zero weight becomes middle grey, and the weight with the
    largest magnitude becomes black if negative or white if positive, so grey means zero in every tile.
    """
    images = []
    for row in weights.detach().cpu():           # row: (12288,), one unit's weight for every input value
        image = row.view(3, 64, 64)              # undo nn.Flatten (channel, height, width)
        image = image.permute(1, 2, 0)           # (64, 64, 3): imshow wants (height, width, channels)
        image = image / image.abs().max()        # now between -1 and 1
        image = 0.5 + 0.5 * image                # now between 0 and 1, with zero weight at 0.5 (grey)
        images.append(image)
    return torch.stack(images)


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
    # 2. Train the linear baseline once (seed 0) and the MLP once per seed, each with its best config
    # ------------------------------
    linear_config = load_best_config("results/train_linear.json")
    mlp_config = load_best_config("results/train_mlp.json")
    # no flips: a flipped permuted image is not the permuted flipped image, so with flips the normal
    # and the permuted MLP below would not see the same information (no effect if train_mlp.py chose no flips)
    mlp_config["flip"] = False

    print("\n====== training the linear baseline ======")
    linear_model, _ = run(linear_config, 0, data, mean, std)

    print("\n====== training the MLP ======")
    mlp_models, _, _, mlp_test_accs = run_over_seeds(mlp_config, data, mean, std)
    mlp_model = mlp_models[0]   # seed 0, used for the weight images

    # ------------------------------
    # 3. First-layer weights as images
    # ------------------------------
    linear_images = weights_to_images(linear_model.linear.weight)            # (10, 64, 64, 3), one template per class
    mlp_images = weights_to_images(mlp_model.network[0].weight[:N_UNITS])    # (N_UNITS, 64, 64, 3), the first N_UNITS hidden units

    plot_images(linear_images, CLASSES, "figures/mlp_inductive_bias_linear_templates.png", n_cols=5)
    print("Saved figures/mlp_inductive_bias_linear_templates.png")
    plot_images(mlp_images, [f"unit {i}" for i in range(N_UNITS)], "figures/mlp_inductive_bias_mlp_units.png", n_cols=8)
    print("Saved figures/mlp_inductive_bias_mlp_units.png")

    # ------------------------------
    # 4. The trained MLP on shifted test images
    # ------------------------------
    print("\n====== MLP on test images shifted to the right ======")
    shift_accs = []   # shift_accs[s][i]: accuracy at SHIFTS[s] of the model trained with SEEDS[i]
    for shift in SHIFTS:
        accs = [shifted_test_accuracy(model, mlp_config, data, mean, std, shift) for model in mlp_models]
        shift_accs.append(accs)
        print(f"shift {shift} pixels: test accuracy {mean_std(accs)}")

    # ------------------------------
    # 5. Permuted pixels: one fixed permutation for every split, the MLP retrained from scratch
    # ------------------------------
    generator = torch.Generator().manual_seed(PERMUTATION_SEED)
    permutation = torch.randperm(64 * 64, generator=generator)

    permuted_data = {}
    for split in SPLITS:
        permuted_data[split] = {
            "images": permute_pixels(data[split]["images"], permutation),
            "labels": data[split]["labels"],   # the labels do not change
        }

    # one training image before and after the permutation
    pair = torch.stack([data["train"]["images"][0], permuted_data["train"]["images"][0]])   # (2, 3, 64, 64), uint8
    pair = pair.permute(0, 2, 3, 1) / 255.0   # (2, 64, 64, 3) with values in [0, 1], as imshow wants
    class_name = CLASSES[data["train"]["labels"][0].item()]

    plot_images(pair, [class_name, f"{class_name} (permuted)"], "figures/mlp_inductive_bias_permuted_example.png", n_cols=2, width=0.5 * TEXT_WIDTH)
    print("Saved figures/mlp_inductive_bias_permuted_example.png")

    print("\n====== MLP on permuted pixels, retrained from scratch ======")
    _, _, permuted_train_accs, permuted_test_accs = run_over_seeds(mlp_config, permuted_data, mean, std)

    print(f"permuted pixels, train accuracy over seeds {SEEDS}: {mean_std(permuted_train_accs)}")
    print(f"permuted pixels, test accuracy over seeds {SEEDS}: {mean_std(permuted_test_accs)}")
    print(f"normal pixels,   test accuracy over seeds {SEEDS}: {mean_std(mlp_test_accs)}")

    # ------------------------------
    # 6. Save everything
    # ------------------------------
    results = {
        "linear_config": linear_config,
        "mlp_config": mlp_config,
        "shifts": list(SHIFTS),
        "seeds": list(SEEDS),
        "shift_test_accs": shift_accs,   # one list per shift, one accuracy per seed
        "mlp_test_accs": mlp_test_accs,   # normal pixels, one per seed, to compare with the permuted run
        "permutation_seed": PERMUTATION_SEED,
        "permuted_train_accs": permuted_train_accs,   # one per seed
        "permuted_test_accs": permuted_test_accs,     # one per seed
    }
    save_results(results, "results/mlp_inductive_bias.json")


if __name__ == "__main__":
    main()
