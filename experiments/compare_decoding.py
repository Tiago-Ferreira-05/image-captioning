"""Greedy decoding against beam search with beam sizes 3 and 5, the finished captions ranked by
their total log-probability or by their log-probability divided by their length (length normalization).

Every setting decodes the final GRU captioners of train_gru.py, one per seed in SEEDS, on the validation and test
images. Reported per setting as mean ± std over the seeds: BLEU-4, average caption length, and the number
of distinct words and bigrams. Greedy decoding is beam size 1: with one caption in the beam, both
rankings pick it.

Reads results/train_gru.json and checkpoints/train_gru_seed{seed}.pt, so run train_gru.py first.
"""

import json

import torch

from load_data import CLASSES, load_coco_dominant10
from data import channel_stats, image_loaders
from metrics import bleu4, distinct_ngrams
from models import CNN
from classification import SEEDS, mean_std, normalization_stats, save_results
from captioning import MAX_LEN, MIN_COUNT, build_vocab, tokenize, generate_beam_captions, generate_captions, make_captioner
from plots import plot_decoding
from train import get_device


# ==============================
# Settings
# ==============================
BEAM_SIZES = (3, 5)   # beam size 1 is greedy decoding
SPLITS = ("validation", "test")
N_EXAMPLES = 5        # test images whose captions are printed under every setting


# ==============================
# Helpers
# ==============================
def caption_metrics(captions, references):
    """Return BLEU-4, the average length in words, and the distinct words and bigrams of captions, as a dict."""
    return {
        "bleu": bleu4(captions, references),
        "length": sum(len(caption) for caption in captions) / len(captions),
        "distinct_words": distinct_ngrams(captions, 1),
        "distinct_bigrams": distinct_ngrams(captions, 2),
    }


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data, vocabulary and the real captions
    # ------------------------------
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])   # per-channel mean and std
    word_to_id, id_to_word = build_vocab(data["train"]["captions"], MIN_COUNT)   # the vocabulary the captioners were trained with
    references = {split: [[tokenize(caption) for caption in captions] for captions in data[split]["captions"]]
                  for split in SPLITS}

    # ------------------------------
    # 2. The GRU captioners: settings from results/train_gru.json, weights from checkpoints/
    # ------------------------------
    with open("results/train_gru.json") as f:
        gru_results = json.load(f)
    cnn_config = gru_results["cnn_config"]
    caption_config = gru_results["caption_config"]

    caption_mean, caption_std = normalization_stats(cnn_config, mean, std)   # as the encoder was pretrained
    _, val_image_loader, test_image_loader = image_loaders(data, cnn_config["batch_size"], caption_mean, caption_std)
    loaders = {"validation": val_image_loader, "test": test_image_loader}   # every image once, in dataset order

    device = get_device()
    in_channels = data["train"]["images"].shape[1]
    models = {}
    for seed in SEEDS:
        # the same architecture train_gru.py trained, then its weights
        cnn = CNN(in_channels, len(CLASSES), cnn_config["depth"], cnn_config["width"],
                  cnn_config["activation"], cnn_config["dropout"])
        model = make_captioner(cnn, caption_config, len(id_to_word))
        model.load_state_dict(torch.load(f"checkpoints/train_gru_seed{seed}.pt", map_location=device, weights_only=True))
        models[seed] = model.to(device).eval()   # dropout off: the model behaves the same every time

    # ------------------------------
    # 3. Decode with every setting, for every seed and split
    # ------------------------------
    settings = ["greedy"] + [f"beam {k}{ranking}" for k in BEAM_SIZES for ranking in ("", " norm")]
    runs = []   # one dict per seed, split and setting
    for seed in SEEDS:
        print(f"\n====== seed {seed} ======")
        for split in SPLITS:
            with torch.no_grad():   # only writing captions, not training
                captions = {"greedy": generate_captions(models[seed], loaders[split], id_to_word, MAX_LEN)}
                for beam_size in BEAM_SIZES:
                    by_log_prob, by_normalized = generate_beam_captions(models[seed], loaders[split], id_to_word,
                                                                        beam_size, MAX_LEN)
                    captions[f"beam {beam_size}"] = by_log_prob
                    captions[f"beam {beam_size} norm"] = by_normalized

            for setting in settings:
                result = {"seed": seed, "split": split, "setting": setting,
                          **caption_metrics(captions[setting], references[split])}
                runs.append(result)
                print(f"{split:>10} | {setting:<11} | BLEU-4 {result['bleu']:6.2f} | length {result['length']:5.2f} | "
                      f"distinct words {result['distinct_words']:5d} | distinct bigrams {result['distinct_bigrams']:5d}")

            if split == "validation":
                # check that the loaded weights are train_gru.py's: its validation BLEU-4 was measured the same way
                greedy_bleu = runs[-len(settings)]["bleu"]   # this split's rows start with greedy
                reported = gru_results["val_bleus"][SEEDS.index(seed)]
                print(f"greedy validation BLEU-4 {greedy_bleu:.2f}, train_gru reported {reported:.2f}")
            if seed == SEEDS[0] and split == "test":
                example_captions = captions   # kept for the examples in step 5

    # ------------------------------
    # 4. Table: mean ± std over the seeds
    # ------------------------------
    for split in SPLITS:
        print(f"\n====== {split}, mean ± std over seeds {SEEDS} ======")
        print(f"{'setting':<11} | {'BLEU-4':^17} | {'length (words)':^17} | {'distinct words':^19} | "
              f"{'distinct bigrams':^21}")
        for setting in settings:
            cell = [run for run in runs if run["split"] == split and run["setting"] == setting]
            # float(), since mean_std cannot average the integer counts
            print(f"{setting:<11} | {mean_std([run['bleu'] for run in cell])} | "
                  f"{mean_std([run['length'] for run in cell])} | "
                  f"{mean_std([float(run['distinct_words']) for run in cell])} | "
                  f"{mean_std([float(run['distinct_bigrams']) for run in cell])}")

    # ------------------------------
    # 5. Examples: test captions of seed 0 under every setting
    # ------------------------------
    # images where all settings write the same caption show no trade-off, so only the others are printed
    n_test = len(references["test"])
    differ = [i for i in range(n_test) if len({tuple(example_captions[s][i]) for s in settings}) > 1]
    print(f"\n====== examples (seed {SEEDS[0]}, test) ======")
    print(f"all settings agree on {n_test - len(differ)} of {n_test} test images; "
          f"the first {N_EXAMPLES} where they differ:")
    for i in differ[:N_EXAMPLES]:
        print(f"\ntest image {i}, real: {data['test']['captions'][i][0]}")
        for setting in settings:
            print(f"  {setting:<11} {' '.join(example_captions[setting][i])}")

    # ------------------------------
    # 6. Figure and save
    # ------------------------------
    plot_decoding(runs, settings, "figures/compare_decoding.png")
    print("\nSaved figures/compare_decoding.png")

    results = {
        "cnn_config": cnn_config,
        "caption_config": caption_config,
        "seeds": list(SEEDS),
        "beam_sizes": list(BEAM_SIZES),
        "max_len": MAX_LEN,
        "settings": settings,
        "runs": runs,   # one dict per seed, split and setting
        "agreeing_test_images": n_test - len(differ),   # seed 0: all settings write the same caption
    }
    save_results(results, "results/compare_decoding.json")


if __name__ == "__main__":
    main()
