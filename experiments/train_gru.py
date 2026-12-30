"""An RNN captioner. A CNN encoder, pretrained on the classification task, trained jointly
with a GRU decoder. The settings are searched with seed 0; the final settings are trained with every
seed in SEEDS, each with its own pretrained CNN, and BLEU-4 is reported as mean ± std over the seeds.

The CNN settings are loaded from results/train_cnn.json, so run train_cnn.py first. The final captioners' weights
are saved to checkpoints/train_gru_seed{seed}.pt for compare_decoding.py; checkpoints/ is never committed (*.pt is gitignored).
"""

import json
import os

import torch

from load_data import CLASSES, load_coco_dominant10
from data import channel_stats
from metrics import CLASS_SYNONYMS, bleu4
from classification import SEEDS, mean_std, run, normalization_stats, save_results
from plots import plot_caption_curves, plot_caption_examples
from captioning import MAX_LEN, MIN_COUNT, build_vocab, tokenize, generate_captions, make_caption_loaders, run_captioner


# ==============================
# Settings
# ==============================
# the new settings of the captioner, searched one at a time as for the MLP and the CNN;
# the CNN settings are not searched again, they come from train_cnn.py
SEARCH_GRID_CAPTION = {
    "lr": [0.003, 0.001, 0.0003],      # Adam learning rate
    "hidden_size": [128, 256, 512],    # size of the GRU's memory
    "embed_size": [64, 128, 256],      # numbers per word vector
}
# same stop rule as for the MLP and the CNN, but in BLEU-4 points: a pass that raises the best validation BLEU-4
# by this much or less ends the search
MIN_PASS_GAIN_BLEU = 1.0
N_EXAMPLES = 4   # good test captions shown (right class named), and as many bad ones (a wrong class named)


# ==============================
# Example captions
# ==============================
def named_classes(words):
    """Return the classes whose name, a synonym or its plural appears in words (a list of tokens).

    The same rule as metrics.class_mention_accuracy, which only says whether the right class is named.
    """
    names = []
    for class_name, synonyms in CLASS_SYNONYMS.items():
        forms = {synonym + suffix for synonym in synonyms for suffix in ("", "s")}
        if any(word in forms for word in words):
            names.append(class_name)
    return names


def pick_examples(captions, references, labels, n_examples):
    """Return (good, bad), two lists of n_examples image indices, each image of a different class.

    good: captions that name their image's class, highest BLEU-4 first.
    bad: captions that name a wrong class and not the right one, lowest word overlap first, where word
    overlap is the share of the caption's words found in any of the image's references.
    """
    scored = []
    for i, (caption, refs, label) in enumerate(zip(captions, references, labels)):
        ref_words = {word for ref in refs for word in ref}
        overlap = sum(word in ref_words for word in caption) / max(len(caption), 1)
        scored.append((i, CLASSES[int(label)], named_classes(caption), bleu4([caption], [refs]), overlap))

    def one_per_class(candidates):
        chosen, seen = [], set()
        for i, label, *_ in candidates:
            if label not in seen and len(chosen) < n_examples:
                chosen.append(i)
                seen.add(label)
        return chosen

    right = [row for row in scored if row[1] in row[2]]
    wrong = [row for row in scored if row[2] and row[1] not in row[2]]
    good = one_per_class(sorted(right, key=lambda row: (-row[3], -row[4])))
    bad = one_per_class(sorted(wrong, key=lambda row: row[4]))
    return good, bad


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data
    # ------------------------------
    data = load_coco_dominant10()                          # the images, labels and captions
    mean, std = channel_stats(data["train"]["images"])     # per-channel mean and std

    # ------------------------------
    # 2. Pretrain the CNN encoder on the classification task
    # ------------------------------
    with open("results/train_cnn.json") as f:
        cnn_config = json.load(f)["cnn_config"]            # the settings train_cnn.py chose (depth, width, lr...)

    print("\n====== pretraining the CNN on the classes ======")
    cnn, history = run(cnn_config, 0, data, mean, std)     # trains the CNN on the classes with seed 0
    best_val_acc = max(history["val_score"])               # run() kept the weights of this epoch
    print(f"best validation epoch {history['best_epoch']}: validation accuracy {best_val_acc:.4f}")

    # ------------------------------
    # 3. Prepare the captions: words -> numbers, grouped into batches
    # ------------------------------
    word_to_id, id_to_word = build_vocab(data["train"]["captions"], MIN_COUNT)   # vocabulary from the training captions
    caption_mean, caption_std = normalization_stats(cnn_config, mean, std)       # same normalization as the pretrained CNN

    # caption loaders: every image once per caption, for training and the loss;
    # image loaders: every image once, in dataset order, for writing captions (greedy decoding)
    train_loader, val_loader, val_image_loader, test_image_loader = make_caption_loaders(
        data, word_to_id, cnn_config["batch_size"], caption_mean, caption_std)

    # the 5 real captions of every validation image, as lists of words, for BLEU-4
    val_references = [[tokenize(caption) for caption in captions] for captions in data["validation"]["captions"]]

    # ------------------------------
    # 4. Search, one setting at a time (seed 0, validation only)
    # ------------------------------
    caption_config = {"lr": 0.003, "hidden_size": 128, "embed_size": 64}   # start: the first value of each

    _, history = run_captioner(caption_config, 0, cnn, train_loader, val_loader,
                               val_image_loader, id_to_word, val_references)
    config_bleu = max(history["val_score"])   # val BLEU-4 of the start config, the score pass 1 must beat
    print(f"start config: best val BLEU-4 {config_bleu:.2f}")

    # every pass searches all the settings, starting from the result of the pass before (9 runs each), so
    # the stop check starts at pass 1 (for the MLP and the CNN, pass 1 searched only the model hyperparameters)
    pass_number = 1
    while True:
        print(f"\n====== captioner search pass {pass_number} ======")
        bleu_before_pass = config_bleu
        for name in SEARCH_GRID_CAPTION:
            best_value = caption_config[name]
            best_bleu = -1
            for value in SEARCH_GRID_CAPTION[name]:
                trial = dict(caption_config)   # a copy of the best settings so far ...
                trial[name] = value            # ... with only this setting changed
                model, history = run_captioner(trial, 0, cnn, train_loader, val_loader,
                                               val_image_loader, id_to_word, val_references)
                bleu = max(history["val_score"])   # validation BLEU-4 of the best epoch
                print(f"{name} = {value}: best val BLEU-4 {bleu:.2f} (epoch {history['best_epoch']})")
                if bleu > best_bleu:   # strict >, so on a tie the earlier value is kept
                    best_bleu = bleu
                    best_value = value
                    best_model = model        # keep this run, so the final model is not trained twice
                    best_history = history
            caption_config[name] = best_value   # fix the winner before moving to the next setting
            config_bleu = best_bleu             # caption_config is now exactly the winning trial
            print(f"-> keep {name} = {best_value}")

        gain = config_bleu - bleu_before_pass
        print(f"pass {pass_number} raised the best val BLEU-4 by {gain:.2f}")
        if gain <= MIN_PASS_GAIN_BLEU:
            break
        pass_number += 1

    print(f"\nbest captioner config after {pass_number} passes: {caption_config}  (val BLEU-4 {best_bleu:.2f})")

    # ------------------------------
    # 5. Final config over seeds: each seed pretrains its own CNN and trains its own captioner
    # ------------------------------
    # seed 0: the last round of the search (embed_size) already used the best lr and hidden_size,
    # so its winner is exactly the best config trained with seed 0, on the CNN pretrained with seed 0
    models = {0: best_model}
    histories = {0: best_history}
    for seed in SEEDS:
        if seed in models:
            continue
        print(f"\n====== final captioner, seed {seed} ======")
        seed_cnn, _ = run(cnn_config, seed, data, mean, std)   # the CNN pretrained on the classes with this seed
        models[seed], histories[seed] = run_captioner(caption_config, seed, seed_cnn, train_loader, val_loader,
                                                      val_image_loader, id_to_word, val_references)

    # ------------------------------
    # 6. Learning curves: loss and perplexity, mean ± std over the seeds
    # ------------------------------
    plot_caption_curves([histories[seed] for seed in SEEDS], SEEDS, "figures/train_gru_curves.png")
    print("Saved figures/train_gru_curves.png")

    # ------------------------------
    # 7. BLEU-4 on validation and test, per seed and as mean ± std
    # ------------------------------
    # the test set is used only here, once per seed, on the final models
    test_references = [[tokenize(caption) for caption in captions] for captions in data["test"]["captions"]]
    val_bleus, test_bleus, test_captions_per_seed = [], [], []
    for seed in SEEDS:
        model = models[seed]
        model.eval()            # dropout off: the model behaves the same every time
        with torch.no_grad():   # no gradients: only writing captions, not training
            captions = generate_captions(model, test_image_loader, id_to_word, MAX_LEN)   # one per test image
        val_bleus.append(max(histories[seed]["val_score"]))   # best epoch's validation BLEU-4, measured during training
        test_bleus.append(bleu4(captions, test_references))
        test_captions_per_seed.append(captions)
        print(f"seed {seed}: BLEU-4 validation {val_bleus[-1]:.2f}, test {test_bleus[-1]:.2f}")
    print(f"BLEU-4 over seeds {SEEDS}: validation {mean_std(val_bleus)}, test {mean_std(test_bleus)}")
    test_captions = test_captions_per_seed[0]   # seed 0's captions, for the examples below

    # ------------------------------
    # 8. Examples (seed 0): good ones name the right class, bad ones a wrong class
    # ------------------------------
    test_labels = data["test"]["labels"]
    good, bad = pick_examples(test_captions, test_references, test_labels, N_EXAMPLES)
    tags = []
    for i in good + bad:
        named = "" if i in good else f" · named: {', '.join(named_classes(test_captions[i]))}"
        tags.append(f"class: {CLASSES[int(test_labels[i])]}{named}\nBLEU-4: {bleu4([test_captions[i]], [test_references[i]]):.0f}")
    plot_caption_examples(data["test"]["images"][good + bad], tags,
                          [" ".join(test_captions[i]).replace(" .", ".") for i in good + bad],
                          [data["test"]["captions"][i][0].strip() for i in good + bad],   # the first of the 5 human captions
                          ["Right class named: highest BLEU-4, one image per class",
                           "Wrong class named: lowest word overlap, one image per class"],
                          "figures/train_gru_examples.png")
    print("Saved figures/train_gru_examples.png")

    # ------------------------------
    # 9. Save everything
    # ------------------------------
    results = {
        "cnn_config": cnn_config,           # the encoder settings, from train_cnn.py
        "caption_config": caption_config,   # the best lr, hidden_size, embed_size
        "seeds": list(SEEDS),
        "histories": [histories[seed] for seed in SEEDS],   # per seed: losses and validation BLEU-4 per epoch
        "val_bleus": val_bleus,                              # per seed, in the order of "seeds"
        "test_bleus": test_bleus,
        "val_bleu_mean": torch.tensor(val_bleus).mean().item(),
        "val_bleu_std": torch.tensor(val_bleus).std().item(),     # sample std (n - 1), as mean_std
        "test_bleu_mean": torch.tensor(test_bleus).mean().item(),
        "test_bleu_std": torch.tensor(test_bleus).std().item(),
    }
    save_results(results, "results/train_gru.json")

    os.makedirs("checkpoints", exist_ok=True)
    for seed in SEEDS:
        path = f"checkpoints/train_gru_seed{seed}.pt"
        torch.save(models[seed].state_dict(), path)   # weights only; the settings are in results/train_gru.json
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
