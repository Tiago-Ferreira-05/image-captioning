"""Code shared by the image classification experiments: settings, loss, prediction, training runs,
shift and permutation experiments, and results."""

import json
import math
import os

import torch
import torch.nn.functional as F

from load_data import CLASSES
from torch.utils.data import DataLoader

from data import ImageDataset, image_datasets, image_loaders
from train import set_seed, get_device, train
from models import LinearClassifier, MLP, CNN
from metrics import accuracy


# ==============================
# Settings
# ==============================
BATCH_SIZE = 64  # default for config["batch_size"]
EPOCHS = 40      # maximum number of epochs, the same for every classifier
PATIENCE = 10    # early stopping: stop after this many epochs without a new best val accuracy
SEEDS = (0, 1, 2)
# from pass 2 on, when every pass searches all hyperparameters, a pass that raises the best val
# accuracy by this much or less ends the search:
# 1.96 * sqrt(0.5 * 0.5 / 1000) = 0.031 is the 95% margin of error of an accuracy measured on the
# 1000 validation images, whatever the accuracy, so a smaller gain may be noise
MIN_PASS_GAIN = 0.03

# ==============================
# Helpers
# ==============================
def loss_fn(model, batch):
    """Return the mean cross-entropy of one mini-batch; train() calls it as loss_fn(model, batch)."""
    images, labels = batch
    return F.cross_entropy(model(images), labels)


@torch.no_grad()  # evaluation only, so skip gradient tracking (saves time and memory)
def predict(model, loader):
    """Return the predicted class of every image in loader, shape (N,)."""
    device = get_device()
    all_preds = []
    for images, labels in loader:
        logits = model(images.to(device))      # (B, n_classes), one score per class
        preds = logits.argmax(dim=1)           # (B,), the class with the highest score
        all_preds.append(preds.cpu())
    return torch.cat(all_preds)                # (N,), all batches joined


def normalization_stats(config, mean, std):
    """Return (mean, std) to normalize the pixels with. (None, None) if config turns normalization off."""
    if config["normalize"]:
        return mean, std
    return None, None


def make_optimizer(model, config):
    """Return the optimizer (SGD or Adam) and the lr scheduler (None for a constant lr) set by config."""
    if config["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["lr"],
            momentum=config["momentum"],
            weight_decay=config["weight_decay"],    # L2 penalty on the weights
        )
    elif config["optimizer"] == "adam":
        # Adam keeps its own running averages of the gradients, so config["momentum"] is not used
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["lr"],
            weight_decay=config["weight_decay"],    # L2 penalty on the weights
        )
    else:
        raise ValueError(f"unknown optimizer: {config['optimizer']}")

    if config["scheduler"] == "none":
        scheduler = None
    elif config["scheduler"] == "step":
        # lr x 0.1 every quarter of EPOCHS, rounded up so there are always 3 drops
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=math.ceil(EPOCHS / 4), gamma=0.1)
    elif config["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    else:
        raise ValueError(f"unknown scheduler: {config['scheduler']}")

    return optimizer, scheduler


# ==============================
# Training runs
# ==============================
def run(config, seed, data, mean, std):
    """Train the model in config["model"] ("linear", "mlp" or "cnn") with the settings in config and return (model, history).

    Only the validation set is used, never the test set.
    """
    set_seed(seed)  # fixes the initial weights and the order train_loader shuffles in
    mean, std = normalization_stats(config, mean, std)
    train_loader, val_loader, test_loader = image_loaders(data, batch_size=config["batch_size"], mean=mean, std=std, flip=config["flip"])

    N, C, H, W = data["train"]["images"].shape
    input_size = C*H*W
    n_classes = len(CLASSES)

    # nested so it can use val_loader and data; train() passes only model
    def val_score_fn(model):
        preds = predict(model, val_loader)
        return accuracy(preds, data["validation"]["labels"])

    if config["model"] == "linear":
        model = LinearClassifier(input_size, n_classes)
    elif config["model"] == "mlp":
        model = MLP(input_size, n_classes, config["depth"], config["width"], config["activation"], config["dropout"])
    elif config["model"] == "cnn":
        model = CNN(C, n_classes, config["depth"], config["width"], config["activation"], config["dropout"],
                    padding_mode=config.get("padding_mode", "zeros"))   # configs without the key use zero padding
    else:
        raise ValueError(f"unknown model: {config['model']}")

    device = get_device()
    model = model.to(device)
    optimizer, scheduler = make_optimizer(model, config)
    history = train(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_score_fn=val_score_fn,
        epochs=EPOCHS,                # maximum number of epochs
        scheduler=scheduler,
        patience=config["patience"],  # None: train all EPOCHS
        grad_clip=None,               # no gradient clipping
        device=None,                  # GPU if there is one, else CPU
        verbose=False,                # the search prints one line per config instead
    )

    return model, history


def run_over_seeds(config, data, mean, std):
    """Train config once per seed in SEEDS and return (models, histories, train_accs, test_accs).

    Each is a list with one entry per seed. Models, train and test results are those of the checkpoint
    with the best validation accuracy.
    """
    eval_mean, eval_std = normalization_stats(config, mean, std)   # same preprocessing as in run(), here only for evaluation loader
    train_loader, val_loader, test_loader = image_loaders(data, batch_size=config["batch_size"], mean=eval_mean, std=eval_std)
    # train_loader shuffles, so its predictions would not line up with data["train"]["labels"];
    # this one keeps the dataset order (and never flips) and is used only to measure train accuracy
    train_eval_loader = DataLoader(image_datasets(data, mean=eval_mean, std=eval_std)["train"], batch_size=config["batch_size"], shuffle=False)

    models = []
    histories = []
    train_accs = []
    test_accs = []
    for seed in SEEDS:
        print(f"\n====== seed {seed} ======")
        model, history = run(config, seed, data, mean, std)

        # train() restored the best validation epoch, so model is that checkpoint
        train_preds = predict(model, train_eval_loader)
        train_acc = accuracy(train_preds, data["train"]["labels"])
        test_preds = predict(model, test_loader)
        test_acc = accuracy(test_preds, data["test"]["labels"])

        print(f"best validation epoch {history['best_epoch']}: train accuracy {train_acc:.4f}, test accuracy {test_acc:.4f}")

        models.append(model)
        histories.append(history)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

    return models, histories, train_accs, test_accs


# ==============================
# Shift and permutation experiments
# ==============================
def shifted_test_accuracy(model, config, data, mean, std, shift):
    """Return the accuracy of model on the test images, each moved right by shift pixels.

    The shift wraps around, so the columns pushed out on the right reappear on the left.
    The images get the preprocessing that config sets for training.
    """
    mean, std = normalization_stats(config, mean, std)

    images = torch.roll(data["test"]["images"], shifts=shift, dims=3)   # dims=3 is the width axis
    loader = DataLoader(ImageDataset(images, data["test"]["labels"], mean, std), batch_size=config["batch_size"])
    preds = predict(model, loader)
    return accuracy(preds, data["test"]["labels"])


def permute_pixels(images, permutation):
    """Return images (N, 3, H, W) with their pixel positions shuffled by permutation, shape (H*W,).

    Positions are numbered row by row, and output position i takes the input pixel at position
    permutation[i]. All images and channels get the same shuffle, so every pixel keeps its color.
    """
    N, C, H, W = images.shape
    flat = images.view(N, C, H * W)    # (N, 3, 4096): each channel as one long row of pixels
    flat = flat[:, :, permutation]     # new position i gets the old pixel permutation[i]
    return flat.view(N, C, H, W)       # back to (N, 3, 64, 64)


# ==============================
# Results
# ==============================
def mean_std(values):
    """Return values as "mean ± std", with the sample standard deviation (divides by n - 1)."""
    values = torch.tensor(values)
    return f"{values.mean():.4f} ± {values.std():.4f}"


def save_results(results, path):
    """Write results to the JSON file at path, creating its folder if needed, and print the path."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {path}")


def load_best_config(path):
    """Return the "best_config" saved in the JSON file path by an earlier experiment."""
    with open(path) as f:
        return json.load(f)["best_config"]
