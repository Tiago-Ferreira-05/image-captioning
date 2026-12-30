"""MLP vs CNN encoder, and frozen vs jointly trained encoder, with every seed in SEEDS.

Each seed pretrains its own MLP and CNN on the classes, with the settings train_mlp.py and train_cnn.py
chose. Each encoder then gets two captioners: one with the encoder frozen, one with the encoder fine-tuned
together with the decoder ("joint"). Only freezing differs between the two. All captioners use the decoder
settings train_gru.py chose. Reported per run: validation and test BLEU-4, test class mention accuracy, the encoder's
classification test accuracy, and the number of parameters.

Reads results/train_mlp.json, results/train_cnn.json and results/train_gru.json, so run train_mlp.py,
train_cnn.py and train_gru.py first.
"""

import json

import torch

from load_data import load_coco_dominant10
from data import channel_stats
from metrics import accuracy, bleu4, class_mention_accuracy
from classification import SEEDS, load_best_config, mean_std, normalization_stats, predict, run, save_results
from captioning import MAX_LEN, MIN_COUNT, build_vocab, tokenize, generate_captions, make_caption_loaders, run_captioner
from plots import plot_classifier_vs_captioner
from train import count_parameters


# ==============================
# Settings
# ==============================
ENCODERS = ("mlp", "cnn")
MODES = ("frozen", "joint")   # joint: the pretrained encoder is fine-tuned together with the decoder


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data, vocabulary and the real captions
    # ------------------------------
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])   # per-channel mean and std
    word_to_id, id_to_word = build_vocab(data["train"]["captions"], MIN_COUNT)   # training captions only
    val_references = [[tokenize(caption) for caption in captions] for captions in data["validation"]["captions"]]
    test_references = [[tokenize(caption) for caption in captions] for captions in data["test"]["captions"]]
    test_labels = data["test"]["labels"]

    # how often the first real caption of each test image names its class: what a human caption reaches
    human_mention = class_mention_accuracy([references[0] for references in test_references], test_labels)
    print(f"class mention accuracy of the first real test caption: {human_mention:.4f}")

    # ------------------------------
    # 2. Settings from earlier questions
    # ------------------------------
    encoder_configs = {"mlp": load_best_config("results/train_mlp.json")}
    with open("results/train_cnn.json") as f:
        encoder_configs["cnn"] = json.load(f)["cnn_config"]
    with open("results/train_gru.json") as f:
        gru_results = json.load(f)
    caption_config = gru_results["caption_config"]                 # lr, hidden_size, embed_size chosen by train_gru.py
    batch_size = gru_results["cnn_config"]["batch_size"]          # the GRU captioner's batch size, the same for every captioner

    # ------------------------------
    # 3. Every encoder, seed and mode
    # ------------------------------
    runs = []
    for encoder in ENCODERS:
        config = encoder_configs[encoder]
        caption_mean, caption_std = normalization_stats(config, mean, std)   # as this encoder was pretrained
        train_loader, val_loader, val_image_loader, test_image_loader = make_caption_loaders(
            data, word_to_id, batch_size, caption_mean, caption_std)

        for seed in SEEDS:
            print(f"\n====== {encoder.upper()} encoder, seed {seed} ======")
            classifier, _ = run(config, seed, data, mean, std)   # pretrained on the classes with this seed
            classifier_test_acc = accuracy(predict(classifier, test_image_loader), test_labels)
            print(f"classification test accuracy {classifier_test_acc:.4f}")

            for mode in MODES:
                model, history = run_captioner(caption_config, seed, classifier, train_loader, val_loader,
                                               val_image_loader, id_to_word, val_references,
                                               frozen=(mode == "frozen"))
                model.eval()            # dropout off: the model behaves the same every time
                with torch.no_grad():   # only writing captions, not training
                    test_captions = generate_captions(model, test_image_loader, id_to_word, MAX_LEN)
                result = {
                    "encoder": encoder,
                    "mode": mode,
                    "seed": seed,
                    "classifier_test_acc": classifier_test_acc,
                    "val_bleu": max(history["val_score"]),   # best epoch's validation BLEU-4
                    "test_bleu": bleu4(test_captions, test_references),
                    "class_mention": class_mention_accuracy(test_captions, test_labels),
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "trainable_parameters": count_parameters(model),   # counts only weights with requires_grad
                    "best_epoch": history["best_epoch"],
                }
                runs.append(result)
                print(f"{mode}: val BLEU-4 {result['val_bleu']:.2f}, test BLEU-4 {result['test_bleu']:.2f}, "
                      f"class mention {result['class_mention']:.4f} (best epoch {result['best_epoch']})")

    # ------------------------------
    # 4. Table: mean ± std over the seeds
    # ------------------------------
    print(f"\n{'encoder':>7} | {'mode':>6} | {'parameters':>10} | {'trainable':>10} | {'classifier acc':^17} | "
          f"{'val BLEU-4':^17} | {'test BLEU-4':^17} | {'class mention':^17}")
    for encoder in ENCODERS:
        for mode in MODES:
            cell = [result for result in runs if result["encoder"] == encoder and result["mode"] == mode]
            print(f"{encoder:>7} | {mode:>6} | {cell[0]['parameters']:>10,} | {cell[0]['trainable_parameters']:>10,} | "
                  f"{mean_std([r['classifier_test_acc'] for r in cell])} | {mean_std([r['val_bleu'] for r in cell])} | "
                  f"{mean_std([r['test_bleu'] for r in cell])} | {mean_std([r['class_mention'] for r in cell])}")

    # ------------------------------
    # 5. Does a better classifier make a better captioner? One point per run
    # ------------------------------
    plot_classifier_vs_captioner(runs, human_mention, "figures/compare_encoders.png")
    print("Saved figures/compare_encoders.png")

    # ------------------------------
    # 6. Save
    # ------------------------------
    results = {
        "encoder_configs": encoder_configs,
        "caption_config": caption_config,
        "batch_size": batch_size,
        "human_class_mention": human_mention,
        "runs": runs,   # one dict per encoder, mode and seed
    }
    save_results(results, "results/compare_encoders.json")


if __name__ == "__main__":
    main()
