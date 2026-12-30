"""Plots: learning curves for the history dicts returned by train(), confusion matrices, image grids,
accuracy under shifts, the captioning plots (caption lengths, captioner curves, caption examples,
encoders, decoding), and the Transformer's attention maps.

Every figure is saved as a PNG, sized to the text width of an A4 page and set in Latin Modern Roman 10,
the LaTeX font, loaded from fonts/ so every machine draws the same text.
"""

import os

import matplotlib

matplotlib.use("Agg")  # save files only, so a run never waits on a window
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextToPath
from matplotlib.ticker import MaxNLocator
import torch
import torch.nn.functional as F
import math


# ==============================
# Style
# ==============================
TEXT_WIDTH = 6.3   # inches: an A4 page with 2.5 cm margins
SEED_COLORS = ["#4e79a7", "#f28e2b", "#59a14f"]   # Tableau 10, one color per seed
MODEL_COLORS = {"linear": "#76b7b2", "mlp": "#4e79a7", "cnn": "#e15759", "cnn_circular": "#b07aa1",
                "resnet18": "#59a14f"}   # the same model has the same color everywhere
MODEL_LABELS = {"linear": "linear", "mlp": "MLP", "cnn": "CNN, zero padding", "cnn_circular": "CNN, circular padding"}
INK = "#3a3a3a"
MUTED = "#5b5d63"
GREY = "#888888"
DASHED = (0, (3, 3))
DOTTED = (0, (1, 1.5))

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")   # Latin Modern Roman 10, GUST licence
for name in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf"):
    font_manager.fontManager.addfont(os.path.join(FONT_DIR, name))
# every optical size of Latin Modern (5 to 17 pt) has the same family name, and an installed TeX Live
# adds them all; matplotlib then picks one by version-dependent rules (3.11 took the wide 5 pt cut),
# so only the files in fonts/ are kept under that name
font_manager.fontManager.ttflist = [font for font in font_manager.fontManager.ttflist
                                    if font.name != "Latin Modern Roman" or os.path.dirname(font.fname) == FONT_DIR]
plt.rcParams["font.family"] = "Latin Modern Roman"

plt.rcParams.update({
    "font.size": 10,
    "axes.prop_cycle": plt.cycler(color=SEED_COLORS),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#3a3a3a",
    "xtick.color": "#3a3a3a",
    "ytick.color": "#3a3a3a",
    "grid.color": "#e3e3e3",
    "grid.linewidth": 0.6,
    "legend.facecolor": "white",   # opaque legends, so lines never cross their text
    "legend.edgecolor": "none",
    "legend.framealpha": 1,
    "legend.fontsize": 8,
})


def save_figure(fig, path):
    """Save fig to path as a PNG, creating the folder if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ==============================
# Learning curves
# ==============================
def plot_history(histories, path, score_label="validation accuracy"):
    """Plot training loss and validation score per epoch over seeds as two PNGs, path with "_seeds" and
    "_mean" before ".png".

    histories is a list of dicts from train(), one per seed. The "_seeds" figure draws one line per
    seed, with each seed's kept (best validation) epoch as a dashed line in its color; the dashes of
    different seeds interleave, so seeds that kept the same epoch all stay visible. The "_mean" figure
    draws the mean ± one sample standard deviation on the epochs every seed reached, then a dotted
    line that averages the seeds still running.
    """
    n_seeds = len(histories)
    n_epochs = max(len(history["train_loss"]) for history in histories)
    n_common = min(len(history["train_loss"]) for history in histories)   # epochs every seed reached
    panels = (("train_loss", "training loss"), ("val_score", score_label))
    seeds_fig, seeds_axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.42 * TEXT_WIDTH), layout="constrained")
    mean_fig, mean_axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.42 * TEXT_WIDTH), layout="constrained")

    for (key, label), seeds_ax, mean_ax in zip(panels, seeds_axes, mean_axes):
        # 1. One line per seed, with its kept epoch
        for i, history in enumerate(histories):
            color = SEED_COLORS[i % len(SEED_COLORS)]
            epochs = range(1, len(history[key]) + 1)
            seeds_ax.plot(epochs, history[key], color=color, lw=1.0, marker="o", ms=2.6)
            # dash 2 points, gap for the other seeds' dashes, shifted by 2 points per seed
            seeds_ax.axvline(history["best_epoch"], color=color, lw=0.9, linestyle=(2 * i, (2, 2 * (n_seeds - 1))))

        # 2. Mean ± std over the seeds, on the epochs all of them reached
        runs = torch.tensor([history[key][:n_common] for history in histories])   # (n_seeds, n_common)
        mean, std = runs.mean(dim=0), runs.std(dim=0)
        epochs = range(1, n_common + 1)
        mean_ax.fill_between(epochs, (mean - std).tolist(), (mean + std).tolist(), color=SEED_COLORS[0], alpha=0.25, lw=0)
        mean_ax.plot(epochs, mean.tolist(), color=SEED_COLORS[0], lw=1.3, marker="o", ms=2.8)

        # 3. After that, the mean of the seeds still running, dotted
        tail = [mean[-1].item()]
        for epoch in range(n_common, n_epochs):
            running = [history[key][epoch] for history in histories if len(history[key]) > epoch]
            tail.append(sum(running) / len(running))
        mean_ax.plot(range(n_common, n_epochs + 1), tail, color=SEED_COLORS[0], lw=1.0, alpha=0.7, linestyle=DOTTED)

        seeds_ax.set_ylabel(label)
        mean_ax.set_ylabel(f"{label} (mean)")
        for ax in (seeds_ax, mean_ax):
            ax.set_xlabel("epoch")
            ax.set_xlim(0, n_epochs + 1)   # both figures share the epoch axis
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # epochs are whole numbers
            ax.grid(True, axis="y")

    _legend_row(seeds_fig, [Line2D([], [], color=SEED_COLORS[i % len(SEED_COLORS)], lw=1.0, marker="o", ms=2.6,
                                   label=f"seed {i}") for i in range(n_seeds)]
                + [Line2D([], [], color=GREY, lw=0.9, linestyle=DASHED, label="kept epoch (seed color)")])
    _legend_row(mean_fig, [Line2D([], [], color=SEED_COLORS[0], lw=1.3, marker="o", ms=2.8, label=f"mean, {n_seeds} seeds"),
                           Patch(color=SEED_COLORS[0], alpha=0.25, label="± 1 std"),
                           Line2D([], [], color=SEED_COLORS[0], lw=1.0, alpha=0.7, linestyle=DOTTED,
                                  label="mean of the seeds still running")])
    stem = path.removesuffix(".png")
    save_figure(seeds_fig, f"{stem}_seeds.png")
    save_figure(mean_fig, f"{stem}_mean.png")


# ==============================
# Confusion matrix
# ==============================
def plot_confusion(matrix, class_names, path):
    """Plot a confusion matrix (rows: true class, columns: predicted class) in greys, and save to path.

    Each row is divided by its total, so the shades and numbers are the fraction of that true
    class predicted as each class, and the diagonal is the per-class accuracy.
    """
    fractions = matrix.float() / matrix.sum(dim=1, keepdim=True)   # (n_classes, n_classes), rows sum to 1
    n_classes = len(class_names)

    fig, ax = plt.subplots(figsize=(0.75 * TEXT_WIDTH, 0.65 * TEXT_WIDTH), constrained_layout=True)
    image = ax.imshow(fractions.tolist(), cmap="Greys", vmin=0, vmax=1)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.8, label="fraction of the true class")
    colorbar.outline.set_visible(False)

    # write each fraction in its cell, dark text on light cells and white text on dark cells
    for i in range(n_classes):
        for j in range(n_classes):
            value = fractions[i, j].item()
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if value > 0.45 else "#222222")

    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, path)


# ==============================
# Accuracy under shifts
# ==============================
def plot_shift(shifts, accs_by_model, path, n_classes=10):
    """Plot test accuracy against the shift in pixels, one line per model, as two PNGs: path, and path
    with "_change" before ".png".

    accs_by_model maps a model name (a key of MODEL_LABELS) to accs[s][i], the accuracy at shifts[s]
    of the model trained with seed i; shifts[0] must be 0. The first figure draws the accuracy, with
    chance level 1 / n_classes dotted. The "_change" figure draws each seed's change from its own
    unshifted accuracy, in percentage points, so the differences between seeds cancel. Both draw
    the mean over seeds with a ± std band.
    """
    acc_fig, acc_ax = plt.subplots(figsize=(0.75 * TEXT_WIDTH, 0.48 * TEXT_WIDTH), layout="constrained")
    change_fig, change_ax = plt.subplots(figsize=(0.75 * TEXT_WIDTH, 0.48 * TEXT_WIDTH), layout="constrained")
    markers = {"linear": "^", "mlp": "o", "cnn": "s", "cnn_circular": "D"}

    handles = []
    for name, accs in accs_by_model.items():
        runs = torch.tensor(accs)        # (n_shifts, n_seeds)
        changes = 100 * (runs - runs[0])   # (n_shifts, n_seeds), each seed against its own shift 0
        color = MODEL_COLORS[name]
        for ax, values in ((acc_ax, runs), (change_ax, changes)):
            mean, std = values.mean(dim=1), values.std(dim=1)
            ax.fill_between(shifts, (mean - std).tolist(), (mean + std).tolist(), color=color, alpha=0.18, lw=0)
            ax.plot(shifts, mean.tolist(), color=color, lw=1.3, marker=markers[name], ms=3.5)
        handles.append(Line2D([], [], color=color, lw=1.3, marker=markers[name], ms=3.5, label=MODEL_LABELS[name]))
    handles.append(Patch(color=GREY, alpha=0.35, label=f"± 1 std, {len(accs[0])} seeds"))

    acc_ax.axhline(1 / n_classes, color=GREY, lw=0.7, linestyle=":")
    acc_ax.text(shifts[-1], 1 / n_classes + 0.005, "chance", ha="right", va="bottom", fontsize=8, color=MUTED)
    acc_ax.set_ylim(0, None)
    acc_ax.set_ylabel("test accuracy")
    change_ax.axhline(0, color=INK, lw=0.7)
    change_ax.set_ylabel("change from no shift (pp)")
    for fig, ax in ((acc_fig, acc_ax), (change_fig, change_ax)):
        ax.set_xlabel("shift to the right (pixels)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # shifts are whole pixels
        ax.grid(True, axis="y")
        _legend_row(fig, handles)
    save_figure(acc_fig, path)
    save_figure(change_fig, f"{path.removesuffix('.png')}_change.png")


# ==============================
# Images in a grid
# ==============================
def plot_images(images, titles, path, n_cols=8, width=TEXT_WIDTH):
    """Plot images (n, H, W, 3) with values in [0, 1] in a grid of n_cols columns, width inches wide,
    and save to path. titles holds one title per image, or is None for no titles.
    """
    n = len(images)
    n_rows = math.ceil(n / n_cols) #é só para fazer o display das imagem na window, não tem nada a ver com o treino do modelo
    tile = width / n_cols   # inches per image
    title_height = 0.2 if titles else 0   # inches above each image for its title
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width, n_rows * (tile + title_height)), squeeze=False,
                             layout="constrained")

    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(images[i].tolist())
            if titles:
                ax.set_title(titles[i], fontsize=8, pad=3)
        ax.axis("off")   # no ticks or frame; also hides the empty cells of the last row

    save_figure(fig, path)


# ==============================
# Captions
# ==============================
TRAIN_COLOR, VAL_COLOR = SEED_COLORS[0], SEED_COLORS[1]
_TEXT_TO_PATH = TextToPath()


def _legend_row(fig, handles, n_cols=None):
    """Draw one legend above all panels of fig, in one row if it fits the figure's width.

    fig must use the constrained layout, which makes room for the legend. With n_cols the legend
    starts from that many columns; it drops columns until it fits.
    """
    for cols in range(n_cols or len(handles), 0, -1):
        legend = fig.legend(handles=handles, loc="outside upper center", ncol=cols, frameon=False,
                            handlelength=1.7, columnspacing=1.2, handletextpad=0.5)
        fig.canvas.draw()
        if legend.get_window_extent().width <= 0.98 * fig.bbox.width:
            return legend
        legend.remove()
    return fig.legend(handles=handles, loc="outside upper center", ncol=1, frameon=False)


def _text_width(text, size, style="normal"):
    """Return the width in inches of text in the figure font at size points."""
    font = font_manager.FontProperties(family="Latin Modern Roman", size=size, style=style)
    return _TEXT_TO_PATH.get_text_width_height_descent(text, font, ismath=False)[0] / 72   # points to inches


def _wrap(text, width, size, style="normal"):
    """Break text into lines no wider than width inches, at spaces, measured in the figure font."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and _text_width(trial, size, style) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines


def plot_lengths(lengths, path, max_shown=30, decode_limit=20):
    """Bar chart of how many training captions have each length, up to max_shown tokens, saved to path.

    A dashed line marks 15 tokens (about 95% of the training captions are at most this long) and a dotted line decode_limit,
    the longest caption greedy decoding writes; the longest caption is written in the corner.
    """
    counts = torch.bincount(lengths)   # counts[k]: number of captions with k tokens
    at_most_15 = (lengths <= 15).float().mean().item()
    fig, ax = plt.subplots(figsize=(0.78 * TEXT_WIDTH, 0.42 * TEXT_WIDTH), layout="constrained")
    ax.set_axisbelow(True)
    ax.bar(range(len(counts)), counts.tolist(), width=0.8, color=TRAIN_COLOR)
    ax.axvline(15.5, color=INK, lw=0.8, linestyle=DASHED)                # between the bars of 15 and 16
    ax.axvline(decode_limit + 0.5, color=GREY, lw=0.9, linestyle=DOTTED)
    ax.text(max_shown - 0.4, counts.max().item() * 0.08, f"longest: {len(counts) - 1} tokens", ha="right", fontsize=8, color=MUTED)
    ax.set_xlim(4.5, max_shown)
    ax.set_xlabel("caption length (tokens)")
    ax.set_ylabel("training captions")
    ax.grid(True, axis="y")
    _legend_row(fig, [Line2D([], [], color=INK, lw=0.8, linestyle=DASHED, label=f"15 tokens: {at_most_15:.1%} are at most this long"),
                      Line2D([], [], color=GREY, lw=0.9, linestyle=DOTTED, label=f"{decode_limit} tokens: greedy decoding limit")])
    save_figure(fig, path)


def plot_caption_curves(histories, seeds, path):
    """Plot training and validation loss (left) and perplexity, exp(loss) (right), as mean ± std over
    the seeds, and save to path (PNG).

    histories is a list of dicts from train(), one per seed, in the order of seeds. The band covers
    the epochs every seed reached; after that a dotted line averages the seeds still running. A dashed
    vertical line marks each kept epoch, labelled with the seeds that kept it.
    """
    n_epochs = max(len(history["train_loss"]) for history in histories)
    n_common = min(len(history["train_loss"]) for history in histories)   # epochs every seed reached
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.44 * TEXT_WIDTH), layout="constrained")

    for ax, transform, ylabel in ((axes[0], lambda loss: loss, "loss (cross-entropy per token)"),
                                  (axes[1], math.exp, "perplexity")):
        for key, color in (("train_loss", TRAIN_COLOR), ("val_loss", VAL_COLOR)):
            # 1. Mean ± std on the epochs all seeds reached
            runs = torch.tensor([[transform(loss) for loss in history[key][:n_common]] for history in histories])
            mean, std = runs.mean(dim=0), runs.std(dim=0)
            epochs = list(range(1, n_common + 1))
            ax.fill_between(epochs, (mean - std).tolist(), (mean + std).tolist(), color=color, alpha=0.22, lw=0)
            ax.plot(epochs, mean.tolist(), color=color, lw=1.3, marker="o", ms=2.4)

            # 2. After that, the mean of the seeds still running, dotted
            tail = [mean[-1].item()]
            for epoch in range(n_common, n_epochs):
                tail.append(sum(transform(h[key][epoch]) for h in histories if len(h[key]) > epoch)
                            / sum(len(h[key]) > epoch for h in histories))
            ax.plot(range(n_common, n_epochs + 1), tail, color=color, lw=1.0, alpha=0.6, linestyle=DOTTED)

        # 3. One line per kept epoch, labelled with every seed that kept it (seeds can share an epoch)
        seeds_at = {}   # kept epoch -> the seeds that kept it
        for seed, history in zip(seeds, histories):
            seeds_at.setdefault(history["best_epoch"], []).append(str(seed))
        for epoch, epoch_seeds in seeds_at.items():
            label = f"seed{'s' if len(epoch_seeds) > 1 else ''} {', '.join(epoch_seeds)}: {epoch}"
            ax.axvline(epoch, color=GREY, lw=0.8, linestyle=DASHED, zorder=0.5)
            ax.text(epoch + 0.12, 0.97, label, transform=ax.get_xaxis_transform(),
                    rotation=90, ha="left", va="top", fontsize=7, color=MUTED)

        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.5, n_epochs + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # epochs are whole numbers
        ax.grid(True, axis="y")
    _legend_row(fig, [Line2D([], [], color=TRAIN_COLOR, lw=1.3, marker="o", ms=2.4, label="training"),
                      Line2D([], [], color=VAL_COLOR, lw=1.3, marker="o", ms=2.4, label="validation"),
                      Patch(color=GREY, alpha=0.35, label=f"± 1 std, {len(histories)} seeds"),
                      Line2D([], [], color=GREY, lw=1.2, linestyle=DOTTED, label="mean, fewer seeds"),
                      Line2D([], [], color=GREY, lw=0.8, linestyle=DASHED, label="kept epoch")])
    save_figure(fig, path)


def plot_caption_examples(images, tags, generated, human, row_titles, path, n_cols=4):
    """Plot uint8 images (n, 3, H, W) in rows of n_cols, and save to path (PNG).

    Each row starts with its title from row_titles. Under each image come its tag in grey (one line per
    "\n" in the tag), the generated caption, and the human caption in grey italics. The layout is
    computed in inches from the measured width of every line, so no text runs into its neighbor.
    """
    tag_size, caption_size = 6.6, 7.0                 # points
    line = lambda size: size * 1.22 / 72               # height of one text line, in inches
    gap, margin, title_height = 0.12, 0.03, 0.24       # inches
    cell = (TEXT_WIDTH - 2 * margin - gap * (n_cols - 1)) / n_cols

    # 1. The text under each image, as (text, size, style, color) lines
    blocks = []
    for tag, gen, hum in zip(tags, generated, human):
        block = [(text, tag_size, "normal", MUTED) for part in tag.split("\n") for text in _wrap(part, cell, tag_size)]
        block += [(text, caption_size, "normal", INK) for text in _wrap("generated: " + gen, cell, caption_size)]
        block += [(text, caption_size, "italic", MUTED) for text in _wrap("human: " + hum, cell, caption_size, "italic")]
        blocks.append(block)

    # 2. Row heights from the tallest block of each row
    rows = [list(range(start, min(start + n_cols, len(images)))) for start in range(0, len(images), n_cols)]
    heights = [title_height + cell + 0.06 + max(sum(line(size) for _, size, _, _ in blocks[i]) for i in row) + 0.18 for row in rows]
    total = sum(heights)

    # 3. Draw, top to bottom; positions are inches from the bottom of the figure
    fig = plt.figure(figsize=(TEXT_WIDTH, total))
    top = total
    for row, height, title in zip(rows, heights, row_titles):
        fig.text(margin / TEXT_WIDTH, (top - 0.02) / total, title, va="top", ha="left", fontsize=8.4, color=INK)
        fig.add_artist(Line2D([margin / TEXT_WIDTH, 1 - margin / TEXT_WIDTH], [(top - title_height + 0.03) / total] * 2,
                              color="#d9dadd", lw=0.6))
        for col, i in enumerate(row):
            x = margin + col * (cell + gap)
            y = top - title_height - cell
            ax = fig.add_axes([x / TEXT_WIDTH, y / total, cell / TEXT_WIDTH, cell / total])
            ax.imshow((images[i].permute(1, 2, 0).float() / 255).tolist())   # (H, W, 3) in [0, 1], for imshow
            ax.axis("off")
            y -= 0.06
            for text, size, style, color in blocks[i]:
                fig.text(x / TEXT_WIDTH, y / total, text, va="top", ha="left", fontsize=size, style=style, color=color)
                y -= line(size)
        top -= height
    save_figure(fig, path)


def plot_classifier_vs_captioner(runs, human_mention, path):
    """Plot each captioner's test BLEU-4 (left) and class mention accuracy (right) against its encoder's
    classification test accuracy, one point per run (so one per seed), and save to path (PNG).

    runs: list of dicts with "encoder" ("mlp", "cnn" or "resnet18"), "mode" ("frozen"/"joint"),
    "classifier_test_acc", "test_bleu" and "class_mention", one per seed, as saved by
    compare_encoders.py (and pretrained_encoder.py for the ResNet). Color and shape follow the encoder, filled marks are joint training, hollow marks a
    frozen encoder. A dashed line marks human_mention, the class mention accuracy of the human captions.
    """
    order = [(encoder, mode) for encoder in ("mlp", "cnn", "resnet18") for mode in ("frozen", "joint")]
    cells = [cell for cell in order if any((run["encoder"], run["mode"]) == cell for run in runs)]
    markers = {"mlp": "o", "cnn": "s", "resnet18": "D"}
    names = {"mlp": "MLP", "cnn": "CNN", "resnet18": "ResNet-18"}
    # 0.67 fits the MLP and CNN, wider for the ResNet
    x_max = max([0.67] + [run["classifier_test_acc"] + 0.06 for run in runs if run["encoder"] == "resnet18"])
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 0.46 * TEXT_WIDTH), layout="constrained")

    for ax, key, ylabel in ((axes[0], "test_bleu", "test BLEU-4"), (axes[1], "class_mention", "class mention accuracy (test)")):
        for encoder, mode in cells:
            points = [run for run in runs if run["encoder"] == encoder and run["mode"] == mode]
            ax.scatter([run["classifier_test_acc"] for run in points], [run[key] for run in points], s=26,
                       marker=markers[encoder], linewidths=1.2, edgecolors=MODEL_COLORS[encoder],
                       facecolors=MODEL_COLORS[encoder] if mode == "joint" else "white", zorder=3)
        if key == "class_mention":
            ax.axhline(human_mention, color=GREY, lw=0.8, linestyle=DASHED)
            ax.text(x_max - 0.01, human_mention - 0.025, f"first human caption: {human_mention:.2f}", ha="right", va="top",
                    fontsize=8, color=MUTED)
            ax.set_ylim(0, 1.03)
        ax.set_xlim(0.25, x_max)
        ax.set_xlabel("encoder's classification accuracy (test)")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y")
    _legend_row(fig, [Line2D([], [], lw=0, marker=markers[encoder], ms=5, mew=1.2, color=MODEL_COLORS[encoder],
                             mfc=MODEL_COLORS[encoder] if mode == "joint" else "white", label=f"{names[encoder]} {mode}")
                      for encoder, mode in cells])
    save_figure(fig, path)


def plot_decoding(runs, settings, path, split="test"):
    """Plot BLEU-4 against average caption length on one split, and save to path (PNG).

    runs: list of dicts with "split", "setting", "bleu" and "length", one per seed, as saved by compare_decoding.py;
    settings: "greedy", then "beam k" and "beam k norm" for each beam size k. Each point is the mean over
    the seeds with the sample std as error bars. Filled marks rank finished captions by total
    log-probability, hollow marks by log-probability divided by length; an arrow joins the two rankings
    of each beam size.
    """
    beam_sizes = sorted({int(setting.split()[1]) for setting in settings if setting != "greedy"})
    colors = dict(zip(beam_sizes, (SEED_COLORS[0], MODEL_COLORS["cnn"])))   # one color per beam size

    def mean_std_of(setting, key):
        values = torch.tensor([run[key] for run in runs if run["split"] == split and run["setting"] == setting])
        return values.mean().item(), values.std().item()

    def point(ax, setting, **style):
        (x, x_std), (y, y_std) = mean_std_of(setting, "length"), mean_std_of(setting, "bleu")
        ax.errorbar(x, y, xerr=x_std, yerr=y_std, ms=5, capsize=2, lw=0.9, **style)
        return x, y

    fig, ax = plt.subplots(figsize=(0.82 * TEXT_WIDTH, 0.56 * TEXT_WIDTH), layout="constrained")
    point(ax, "greedy", fmt="D", color=INK)
    for k in beam_sizes:
        raw = point(ax, f"beam {k}", fmt="o", color=colors[k])
        normalized = point(ax, f"beam {k} norm", fmt="o", color=colors[k], mfc="white", mew=1.2)
        ax.annotate("", normalized, raw, arrowprops=dict(arrowstyle="-|>", color=colors[k], lw=1.1, shrinkA=5, shrinkB=5))
    ax.set_xlabel("average caption length (words)")
    ax.set_ylabel(f"{split} BLEU-4")
    ax.grid(True)
    ax.margins(x=0.12, y=0.14)
    # the legend fills row by row: the beam colors, greedy, then the two rankings
    _legend_row(fig, [Line2D([], [], color=colors[k], lw=1.5, label=f"beam size {k}") for k in beam_sizes]
                     + [Line2D([], [], color=INK, lw=0, marker="D", ms=5, label="greedy (beam size 1)"),
                        Line2D([], [], color=INK, lw=0, marker="o", ms=5, label="ranked by log-probability"),
                        Line2D([], [], color=INK, lw=0, marker="o", ms=5, mfc="white", mew=1.2, label="ranked by log-probability / length")],
                n_cols=3)
    save_figure(fig, path)


# ==============================
# Attention
# ==============================
def _smooth_attention(word_weights, size, sigma):
    """Return one word's attention (side * side,) as a smooth (size, size) map from 0 to 1.

    The map is upsampled (bicubic), blurred with a Gaussian of sigma pixels, and stretched from its
    lowest to its highest value, as the code of Xu et al. (2015) draws it (imshow with no vmin or vmax).
    """
    side = math.isqrt(word_weights.numel())                       # regions per side, 8
    grid = word_weights.float().view(1, 1, side, side)
    smooth = F.interpolate(grid, size=(size, size), mode="bicubic", align_corners=False)   # (1, 1, size, size)
    radius = int(3 * sigma)
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    smooth = F.pad(smooth, (radius, radius, radius, radius), mode="replicate")
    smooth = F.conv2d(smooth, kernel.view(1, 1, 1, -1))           # blur along the width ...
    smooth = F.conv2d(smooth, kernel.view(1, 1, -1, 1))[0, 0]     # ... then along the height: (size, size)
    return (smooth - smooth.min()) / (smooth.max() - smooth.min()).clamp(min=1e-12)   # clamp: a flat map stays 0, not NaN


def plot_attention(images, captions, weights, path):
    """Plot where the Transformer captioner looked for each generated word, and save to path (PNG).

    images: uint8 (n, 3, H, W). captions: n lists of words. weights: n tensors (n_words, n_regions), the
    last block's cross-attention when each word was chosen, with n_regions a square number (8x8 = 64).
    One row per image: the image, then one panel per word, drawn as in Xu et al. (2015): the word's
    attention, smoothed and stretched from its lowest to its highest weight, laid over the image in
    black to white, so the regions the word attends to are bright and the rest is dark.
    """
    n_cols = 1 + max(len(caption) for caption in captions)
    cell = TEXT_WIDTH / n_cols
    fig, axes = plt.subplots(len(images), n_cols, figsize=(TEXT_WIDTH, len(images) * (cell + 0.22) + 0.3),
                             squeeze=False)

    for row, image, caption, image_weights in zip(axes, images, captions, weights):
        picture = (image.permute(1, 2, 0).float() / 255).tolist()   # (H, W, 3) in [0, 1], for imshow
        height = image.shape[1]
        sigma = 0.44 * height / math.isqrt(image_weights.shape[1])  # pixels: 0.44 of a region (3.5 for 64 / 8)
        row[0].imshow(picture)
        row[0].set_title("image", fontsize=7, color=MUTED, pad=2)
        for ax, word, word_weights in zip(row[1:], caption, image_weights):
            ax.imshow(picture)
            ax.imshow(_smooth_attention(word_weights, height, sigma).tolist(), cmap="Greys_r", alpha=0.8,
                      vmin=0, vmax=1, interpolation="bilinear")
            ax.set_title(word, fontsize=7, color=INK, pad=2)
        for ax in row:
            ax.axis("off")   # also hides the empty panels of shorter captions

    fig.suptitle("Where the decoder looks for each word (last block's cross-attention, mean of 4 heads)",
                 fontsize=8.4, color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2, rect=(0, 0, 1, 0.97))   # the top 3% holds the title

    # key beside the title: black (the word's lowest attention) to white (its highest)
    key_ax = fig.add_axes((0.755, 0.957, 0.1, 0.016))
    key = fig.colorbar(plt.cm.ScalarMappable(cmap="Greys_r"), cax=key_ax, orientation="horizontal", ticks=[])
    key.outline.set_visible(False)
    fig.text(0.75, 0.965, "less", ha="right", va="center", fontsize=7, color=MUTED)
    fig.text(0.86, 0.965, "more attention", ha="left", va="center", fontsize=7, color=MUTED)
    save_figure(fig, path)
