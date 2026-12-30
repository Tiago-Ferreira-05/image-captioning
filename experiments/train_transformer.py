"""A Transformer captioner. The CNN encoder of train_gru.py, pretrained on the classification task, gives an
8x8 grid of features that a small Transformer decoder attends to, trained jointly.

The protocol is the one of train_gru.py: the settings are searched one at a time with seed 0, in passes until a
pass gains 1 BLEU-4 point or less, and the final settings are trained with every seed in SEEDS, each with
its own pretrained CNN. For a fair comparison the best RNN captioner of train_gru.py is retrained here with the
same seeds and CNNs, on the same GPU, so both training times are measured the same way. Both are decoded
greedily and with beam search (beam sizes 3 and 5, raw and length-normalized), as in compare_decoding.py.

Reads results/train_cnn.json (the CNN settings) and results/train_gru.json (the RNN settings).
"""

import json

import torch

import captioning   # the RNN captioner's decoding and training run
import transformer_captioning   # the Transformer captioner's, with the same function names
from data import channel_stats
from load_data import CLASSES, load_coco_dominant10
from metrics import bleu4, class_mention_accuracy, distinct_ngrams
from classification import SEEDS, mean_std, normalization_stats, run, save_results
from plots import plot_attention, plot_caption_curves
from experiments.train_gru import named_classes
from train import count_parameters


# ==============================
# Settings
# ==============================
# the Transformer's settings, searched one at a time as in train_gru.py; dropout and heads are fixed in transformer_captioning.py
SEARCH_GRID_TRANSFORMER = {
    "lr": [0.001, 0.0003, 0.0001],   # Adam learning rate
    "d_model": [64, 128, 256],       # numbers per word and per region vector inside the decoder
    "n_layers": [1, 2, 4],           # decoder blocks
}
MIN_PASS_GAIN_BLEU = 1.0   # the stop rule of train_gru.py: a pass that gains this much or less ends the search
BEAM_SIZES = (3, 5)        # beam size 1 is greedy decoding
SPLITS = ("validation", "test")
MODELS = ("rnn", "transformer")
N_ATTENTION_IMAGES = 4     # test images in the attention figure, each of a different class


# ==============================
# Helpers
# ==============================
def decode_all_settings(model, captioner, loader, id_to_word):
    """Return {setting: captions} for greedy decoding and every beam size and ranking in BEAM_SIZES.

    captioner is the module with the model's decoding functions, captioning (RNN) or transformer_captioning (Transformer).
    """
    captions = {"greedy": captioner.generate_captions(model, loader, id_to_word, captioning.MAX_LEN)}
    for beam_size in BEAM_SIZES:
        by_log_prob, by_normalized = captioner.generate_beam_captions(model, loader, id_to_word, beam_size,
                                                                      captioning.MAX_LEN)
        captions[f"beam {beam_size}"] = by_log_prob
        captions[f"beam {beam_size} norm"] = by_normalized
    return captions


def caption_metrics(captions, references, labels):
    """Return BLEU-4, the average length in words, the distinct words and bigrams, and the class mention
    accuracy of captions, as a dict."""
    return {
        "bleu": bleu4(captions, references),
        "length": sum(len(caption) for caption in captions) / len(captions),
        "distinct_words": distinct_ngrams(captions, 1),
        "distinct_bigrams": distinct_ngrams(captions, 2),
        "class_mention": class_mention_accuracy(captions, labels),
    }


def words_with_weights(ids, weights, id_to_word):
    """Return (words, weights) of one greedy caption: its words up to <eos>, and the attention row
    (n_regions,) of each, as a tensor (n_words, n_regions). <bos> and <pad> are skipped as in decode()."""
    words, rows = [], []
    for word_id, row in zip(ids.tolist(), weights):
        if word_id == captioning.EOS_ID:
            break
        if word_id in (captioning.BOS_ID, captioning.PAD_ID):
            continue
        words.append(id_to_word[word_id])
        rows.append(row)
    return words, torch.stack(rows)


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data, settings, vocabulary and loaders
    # ------------------------------
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])   # per-channel mean and std
    with open("results/train_cnn.json") as f:
        cnn_config = json.load(f)["cnn_config"]          # the CNN settings train_cnn.py chose
    with open("results/train_gru.json") as f:
        rnn_config = json.load(f)["caption_config"]      # the best RNN captioner's lr, hidden_size, embed_size

    word_to_id, id_to_word = captioning.build_vocab(data["train"]["captions"], captioning.MIN_COUNT)
    caption_mean, caption_std = normalization_stats(cnn_config, mean, std)   # as the CNN was pretrained
    train_loader, val_loader, val_image_loader, test_image_loader = captioning.make_caption_loaders(
        data, word_to_id, cnn_config["batch_size"], caption_mean, caption_std)
    image_loaders = {"validation": val_image_loader, "test": test_image_loader}   # every image once, in order
    references = {split: [[captioning.tokenize(caption) for caption in captions] for captions in data[split]["captions"]]
                  for split in SPLITS}
    max_positions = transformer_captioning.longest_input(data)   # the decoder needs one position vector per input position

    # the arguments every training run shares, after its config, seed and pretrained CNN
    shared = (train_loader, val_loader, val_image_loader, id_to_word, references["validation"])

    # ------------------------------
    # 2. Pretrain the CNN encoder on the classes (seed 0)
    # ------------------------------
    print("\n====== pretraining the CNN on the classes, seed 0 ======")
    cnns = {}   # seed -> CNN pretrained on the classes with that seed
    cnns[0], history = run(cnn_config, 0, data, mean, std)
    print(f"best validation epoch {history['best_epoch']}: validation accuracy {max(history['val_score']):.4f}")

    # ------------------------------
    # 3. Search, one setting at a time, in passes (seed 0, validation only)
    # ------------------------------
    config = {name: values[0] for name, values in SEARCH_GRID_TRANSFORMER.items()}   # start: the first value of each
    _, history = transformer_captioning.run_transformer_captioner(config, 0, cnns[0], *shared, max_positions)
    config_bleu = max(history["val_score"])   # the score pass 1 must beat
    print(f"start config {config}: best val BLEU-4 {config_bleu:.2f}")

    pass_number = 1
    while True:
        print(f"\n====== transformer search pass {pass_number} ======")
        bleu_before_pass = config_bleu
        for name, values in SEARCH_GRID_TRANSFORMER.items():
            best_value, best_bleu = config[name], -1
            for value in values:
                trial = dict(config)   # a copy of the best settings so far ...
                trial[name] = value    # ... with only this setting changed
                model, history = transformer_captioning.run_transformer_captioner(trial, 0, cnns[0], *shared, max_positions)
                bleu = max(history["val_score"])   # validation BLEU-4 of the best epoch
                print(f"{name} = {value}: best val BLEU-4 {bleu:.2f} (epoch {history['best_epoch']}, "
                      f"{sum(history['seconds']) / 60:.1f} min)")
                if bleu > best_bleu:   # strict >, so on a tie the earlier value is kept
                    best_value, best_bleu = value, bleu
                    best_model, best_history = model, history   # kept, so seed 0 is not trained twice
            config[name] = best_value
            config_bleu = best_bleu   # config is now exactly the winning trial
            print(f"-> keep {name} = {best_value}")

        gain = config_bleu - bleu_before_pass
        print(f"pass {pass_number} raised the best val BLEU-4 by {gain:.2f}")
        if gain <= MIN_PASS_GAIN_BLEU:
            break
        pass_number += 1
    print(f"\nbest transformer config after {pass_number} passes: {config}  (val BLEU-4 {config_bleu:.2f})")

    # ------------------------------
    # 4. Final runs: the Transformer and the RNN of train_gru.py, with every seed, on the same pretrained CNNs
    # ------------------------------
    # seed 0's Transformer is the search's winning run, trained on cnns[0]
    models = {"transformer": {0: best_model}, "rnn": {}}
    histories = {"transformer": {0: best_history}, "rnn": {}}
    for seed in SEEDS:
        print(f"\n====== final runs, seed {seed} ======")
        if seed not in cnns:
            cnns[seed], _ = run(cnn_config, seed, data, mean, std)
        if seed not in models["transformer"]:
            models["transformer"][seed], histories["transformer"][seed] = transformer_captioning.run_transformer_captioner(
                config, seed, cnns[seed], *shared, max_positions)
        models["rnn"][seed], histories["rnn"][seed] = captioning.run_captioner(rnn_config, seed, cnns[seed], *shared)
        for name in MODELS:
            history = histories[name][seed]
            print(f"{name}: best val BLEU-4 {max(history['val_score']):.2f} (epoch {history['best_epoch']}), "
                  f"{sum(history['seconds']) / 60:.1f} min for {len(history['seconds'])} epochs")

    # ------------------------------
    # 5. Write captions with each decoding setting and score them
    # ------------------------------
    settings = ["greedy"] + [f"beam {k}{ranking}" for k in BEAM_SIZES for ranking in ("", " norm")]
    captioners = {"rnn": captioning, "transformer": transformer_captioning}
    runs = []   # one dict per model, seed, split and setting
    for name in MODELS:
        for seed in SEEDS:
            model = models[name][seed].eval()   # dropout off: the model behaves the same every time
            for split in SPLITS:
                with torch.no_grad():           # only writing captions, not training
                    captions = decode_all_settings(model, captioners[name], image_loaders[split], id_to_word)
                for setting in settings:
                    runs.append({"model": name, "seed": seed, "split": split, "setting": setting,
                                 **caption_metrics(captions[setting], references[split], data[split]["labels"])})
                if name == "transformer" and seed == SEEDS[0] and split == "test":
                    attention_captions = captions["greedy"]   # for choosing the attention figure's images

    # ------------------------------
    # 6. Tables: mean ± std over the seeds
    # ------------------------------
    def cell(name, split, setting, key):
        return mean_std([float(r[key]) for r in runs
                         if r["model"] == name and r["split"] == split and r["setting"] == setting])

    for split in SPLITS:
        print(f"\n====== {split} BLEU-4, mean ± std over seeds {SEEDS} ======")
        print(f"{'setting':<11} | {'rnn':^17} | {'transformer':^17}")
        for setting in settings:
            print(f"{setting:<11} | {cell('rnn', split, setting, 'bleu')} | {cell('transformer', split, setting, 'bleu')}")

    summary = {}   # per model: parameters and training time
    for name in MODELS:
        seconds = [sum(histories[name][seed]["seconds"]) for seed in SEEDS]
        per_epoch = [sum(histories[name][seed]["seconds"]) / len(histories[name][seed]["seconds"]) for seed in SEEDS]
        summary[name] = {"parameters": count_parameters(models[name][SEEDS[0]]),   # all trainable: trained jointly
                         "train_minutes": [s / 60 for s in seconds], "seconds_per_epoch": per_epoch}
    print(f"\n====== rnn vs transformer, test, greedy, mean ± std over seeds {SEEDS} ======")
    print(f"{'model':<11} | {'parameters':>10} | {'BLEU-4':^17} | {'class mention':^17} | "
          f"{'train minutes':^17} | {'seconds / epoch':^17}")
    for name in MODELS:
        print(f"{name:<11} | {summary[name]['parameters']:>10,} | {cell(name, 'test', 'greedy', 'bleu')} | "
              f"{cell(name, 'test', 'greedy', 'class_mention')} | {mean_std(summary[name]['train_minutes'])} | "
              f"{mean_std(summary[name]['seconds_per_epoch'])}")

    # ------------------------------
    # 7. Figures: learning curves and attention over the regions (seed 0, test)
    # ------------------------------
    plot_caption_curves([histories["transformer"][seed] for seed in SEEDS], SEEDS, "figures/train_transformer_curves.png")
    print("Saved figures/train_transformer_curves.png")

    # images whose greedy caption names the right class, one per class, in test order
    chosen, seen = [], set()
    for i, (caption, label) in enumerate(zip(attention_captions, data["test"]["labels"].tolist())):
        if CLASSES[label] in named_classes(caption) and CLASSES[label] not in seen:
            chosen.append(i)
            seen.add(CLASSES[label])
        if len(chosen) == N_ATTENTION_IMAGES:
            break
    if len(chosen) < N_ATTENTION_IMAGES:   # too few right captions: fill up with the first other images
        chosen += [i for i in range(len(attention_captions)) if i not in chosen][:N_ATTENTION_IMAGES - len(chosen)]
    model = models["transformer"][SEEDS[0]]
    device = next(model.parameters()).device
    images = torch.stack([test_image_loader.dataset[i][0] for i in chosen]).to(device)   # normalized, as the model saw them
    with torch.no_grad():
        ids, weights = transformer_captioning.greedy_decode(model, images, captioning.MAX_LEN)
    pairs = [words_with_weights(row_ids, row_weights.cpu(), id_to_word) for row_ids, row_weights in zip(ids, weights)]
    plot_attention(data["test"]["images"][chosen], [words for words, _ in pairs], [w for _, w in pairs],
                   "figures/train_transformer_attention.png")
    print("Saved figures/train_transformer_attention.png")

    # ------------------------------
    # 8. Save everything
    # ------------------------------
    results = {
        "cnn_config": cnn_config,
        "rnn_config": rnn_config,
        "transformer_config": config,
        "search_passes": pass_number,
        "seeds": list(SEEDS),
        "settings": settings,
        "histories": {name: [histories[name][seed] for seed in SEEDS] for name in MODELS},
        "summary": summary,
        "runs": runs,   # one dict per model, seed, split and setting
        "attention_images": chosen,
    }
    save_results(results, "results/train_transformer.json")


if __name__ == "__main__":
    main()
