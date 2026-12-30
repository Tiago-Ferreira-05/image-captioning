"""A pretrained image encoder. A ResNet-18 pretrained on ImageNet-1k, frozen, replaces the
from-scratch encoders. The GRU decoder and its settings (chosen by train_gru.py), the tokenizer and
vocabulary, the loss, the training loop, early stopping and greedy decoding are unchanged, so the
encoder is the only difference from the GRU captioners of compare_encoders.py.

The encoder is frozen, so the features of every image are computed once, and only the decoder learns
(the projection of the 512 features to the GRU's first memory, the word embeddings, the GRU and the
output layer). For every seed in SEEDS:
1. a linear probe (multinomial logistic regression) on the features gives the encoder's classification
   accuracy, the counterpart of the classifier accuracy in compare_encoders.py;
2. a captioner is trained on the features and evaluated on the validation and test images with greedy
   decoding and beam search, with the settings of train_transformer.py.
The results are compared with the from-scratch captioners of compare_encoders.py, with the cost of each encoder.

Reads results/train_gru.json, results/compare_encoders.json and results/train_transformer.json, so run
train_gru.py, compare_encoders.py and train_transformer.py first. The first run downloads the ResNet-18
weights (about 45 MB) into torchvision's cache (~/.cache/torch).
"""

import json
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from load_data import CLASSES, load_coco_dominant10
from data import CaptionDataset, PadCollate, image_datasets
from metrics import accuracy, bleu4, class_mention_accuracy
from classification import SEEDS, mean_std, save_results
from plots import plot_classifier_vs_captioner
import captioning   # decode_all_settings needs the module: its greedy and beam search work on cached features too
from captioning import MIN_COUNT, PAD_ID, build_vocab, encode, tokenize, run_captioner
from models import PretrainedResNet
from experiments.train_transformer import SPLITS, caption_metrics, decode_all_settings
from train import count_parameters, get_device, set_seed, train


# ==============================
# Settings
# ==============================
RESOLUTION = 224       # the 64 x 64 images are upsampled to the size ResNet-18 was pretrained at
PROBE_LR = 1e-3        # linear probe: Adam, as the captioners
PROBE_EPOCHS = 50      # the same maximum budget and patience as our image classifiers
PROBE_PATIENCE = 10


# ==============================
# Features and their loaders
# ==============================
def extract_features(encoder, loader, device):
    """Return (features (N, 512), labels (N,)) of every image of loader, in the loader's order.

    This is what keeps the encoder frozen: eval mode (BatchNorm uses the ImageNet statistics and does not
    update them) and no gradients (no weight can change).
    """
    encoder.eval()
    features, labels = [], []
    with torch.no_grad():
        for images, batch_labels in loader:
            features.append(encoder(images.to(device)).cpu())
            labels.append(batch_labels)
    return torch.cat(features), torch.cat(labels)


def feature_caption_loaders(features, data, word_to_id, batch_size):
    """Return (train_loader, val_loader, val_feature_loader, test_feature_loader), as captioning.make_caption_loaders,
    but with every image replaced by its features (512,).

    data.py's CaptionDataset and PadCollate are reused: CaptionDataset only needs a dataset that gives
    (image, label) for image i, and a TensorDataset of (features, labels) does. features[split] is in dataset
    order, so feature i goes with the 5 captions of image i.
    """
    collate = PadCollate(PAD_ID)

    def caption_loader(split, shuffle):   # every image once per caption, for training and the loss
        dataset = CaptionDataset(TensorDataset(*features[split]), data[split]["captions"],
                                 lambda caption: encode(caption, word_to_id))
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    def feature_loader(split):            # every image once, in dataset order, for writing captions
        return DataLoader(TensorDataset(*features[split]), batch_size=batch_size)

    return caption_loader("train", True), caption_loader("validation", False), feature_loader("validation"), feature_loader("test")


# ==============================
# Linear probe
# ==============================
def run_probe(features, seed, batch_size, device):
    """Train a linear classifier on the features with this seed; return {split: accuracy}.

    The epoch with the best validation accuracy is kept, as for our image classifiers.
    """
    set_seed(seed)   # fixes the probe's starting weights and the shuffling order
    train_features, train_labels = features["train"]
    probe = nn.Linear(train_features.shape[1], len(CLASSES))
    train_loader = DataLoader(TensorDataset(train_features, train_labels), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)

    def split_accuracy(model, split):
        x, y = features[split]
        return accuracy(model(x.to(device)).argmax(dim=1).cpu(), y)

    train(probe, optimizer,
          lambda model, batch: F.cross_entropy(model(batch[0]), batch[1]),
          train_loader,
          lambda model: split_accuracy(model, "validation"),
          PROBE_EPOCHS, patience=PROBE_PATIENCE, device=device, verbose=False)
    probe.eval()
    with torch.no_grad():
        return {split: split_accuracy(probe, split) for split in ("train", "validation", "test")}


# ==============================
# Main
# ==============================
def main():
    # ------------------------------
    # 1. Data, vocabulary and the real captions 
    # ------------------------------
    data = load_coco_dominant10()
    word_to_id, id_to_word = build_vocab(data["train"]["captions"], MIN_COUNT)   # training captions only
    val_references = [[tokenize(caption) for caption in captions] for captions in data["validation"]["captions"]]
    test_references = [[tokenize(caption) for caption in captions] for captions in data["test"]["captions"]]
    test_labels = data["test"]["labels"]
    references = {"validation": val_references, "test": test_references}
    device = get_device()

    # ------------------------------
    # 2. Settings and results of the GRU captioners
    # ------------------------------
    with open("results/train_gru.json") as f:
        gru_results = json.load(f)
    with open("results/compare_encoders.json") as f:
        encoder_results = json.load(f)
    caption_config = gru_results["caption_config"]          # lr, hidden_size, embed_size chosen by train_gru.py: not searched again
    batch_size = gru_results["cnn_config"]["batch_size"]   # the batch size of every GRU captioner

    # ------------------------------
    # 3. Features of every image, computed once with the frozen encoder
    # ------------------------------
    encoder = PretrainedResNet(RESOLUTION).to(device)
    encoder_parameters = sum(parameter.numel() for parameter in encoder.parameters())
    images = image_datasets(data)   # every split, pixels only scaled to [0, 1] (the encoder normalizes them)
    start = time.time()
    features = {split: extract_features(encoder, DataLoader(images[split], batch_size=batch_size), device)
                for split in ("train", "validation", "test")}   # no shuffling: dataset order
    extract_seconds = time.time() - start
    print(f"features of the {sum(len(labels) for _, labels in features.values())} images computed in "
          f"{extract_seconds:.1f} s on {device}")

    train_loader, val_loader, val_feature_loader, test_feature_loader = feature_caption_loaders(
        features, data, word_to_id, batch_size)

    # ------------------------------
    # 4. Every seed: linear probe, then the captioner
    # ------------------------------
    runs = []
    decoding_runs = []   # one dict per seed, split and decoding setting, as the "runs" of train_transformer.json
    for seed in SEEDS:
        print(f"\n====== ResNet-18 encoder (frozen), seed {seed} ======")
        probe = run_probe(features, seed, batch_size, device)
        print(f"linear probe: train {probe['train']:.4f}, validation {probe['validation']:.4f}, test {probe['test']:.4f}")

        # the loaders give features, so the captioner's encoder is encoder.feature_extractor(): the identity
        model, history = run_captioner(caption_config, seed, encoder, train_loader, val_loader,
                                       val_feature_loader, id_to_word, val_references, frozen=True)
        model.eval()            # dropout off: the model behaves the same every time
        with torch.no_grad():   # only writing captions, not training
            # greedy and beam search with the settings of train_transformer.py, so all captioners compare
            captions = {split: decode_all_settings(model, captioning, loader, id_to_word)
                        for split, loader in (("validation", val_feature_loader), ("test", test_feature_loader))}
        for split in SPLITS:
            for setting, split_captions in captions[split].items():
                decoding_runs.append({"model": "resnet18", "seed": seed, "split": split, "setting": setting,
                                      **caption_metrics(split_captions, references[split], data[split]["labels"])})
        test_captions = captions["test"]["greedy"]

        result = {
            "encoder": "resnet18",   # encoder and mode as in compare_encoders.json, so the runs plot together
            "mode": "frozen",
            "seed": seed,
            "probe_train_acc": probe["train"],
            "probe_val_acc": probe["validation"],
            "classifier_test_acc": probe["test"],    # same name as in compare_encoders.json
            "val_bleu": max(history["val_score"]),   # best epoch's validation BLEU-4
            "test_bleu": bleu4(test_captions, test_references),
            "class_mention": class_mention_accuracy(test_captions, test_labels),
            "parameters": sum(parameter.numel() for parameter in model.parameters()) + encoder_parameters,
            "trainable_parameters": count_parameters(model),   # the decoder only
            "best_epoch": history["best_epoch"],
            "seconds_per_epoch": sum(history["seconds"]) / len(history["seconds"]),
            "history": history,
        }
        runs.append(result)
        print(f"captioner: val BLEU-4 {result['val_bleu']:.2f}, test BLEU-4 {result['test_bleu']:.2f}, "
              f"class mention {result['class_mention']:.4f} (best epoch {result['best_epoch']})")

    # ------------------------------
    # 5. Table: from scratch vs pretrained, test set, mean ± std over the seeds
    # ------------------------------
    print(f"\n====== test, mean ± std over seeds {SEEDS} ======")
    print(f"{'encoder':>8} | {'mode':>6} | {'parameters':>10} | {'trainable':>10} | {'classifier acc':^17} | "
          f"{'val BLEU-4':^17} | {'test BLEU-4':^17} | {'class mention':^17}")
    rows = [(name, mode, [r for r in encoder_results["runs"] if r["encoder"] == name and r["mode"] == mode])
            for name in ("mlp", "cnn") for mode in ("frozen", "joint")]
    rows.append(("resnet18", "frozen", runs))
    for name, mode, cell in rows:
        print(f"{name:>8} | {mode:>6} | {cell[0]['parameters']:>10,} | {cell[0]['trainable_parameters']:>10,} | "
              f"{mean_std([r['classifier_test_acc'] for r in cell])} | {mean_std([r['val_bleu'] for r in cell])} | "
              f"{mean_std([r['test_bleu'] for r in cell])} | {mean_std([r['class_mention'] for r in cell])}")
    print("(classifier acc of the ResNet: its linear probe)")

    # the figure of compare_encoders.py with the ResNet added: does a better encoder still make a better captioner?
    plot_classifier_vs_captioner(encoder_results["runs"] + runs, encoder_results["human_class_mention"],
                                 "figures/pretrained_encoder.png")
    print("Saved figures/pretrained_encoder.png")

    # ------------------------------
    # 6. Decoding: BLEU-4 per setting, next to the RNN and Transformer of train_transformer.py (mean ± std over the seeds)
    # ------------------------------
    with open("results/train_transformer.json") as f:
        all_decoding_runs = json.load(f)["runs"] + decoding_runs
    names = ("rnn", "transformer", "resnet18")
    settings = list(dict.fromkeys(run["setting"] for run in decoding_runs))   # greedy first, in decoding order
    for split in SPLITS:
        print(f"\n====== {split} BLEU-4 by decoding, mean ± std over seeds {SEEDS} ======")
        print(f"{'setting':<11} | " + " | ".join(f"{name:^17}" for name in names))
        for setting in settings:
            cells = [mean_std([r["bleu"] for r in all_decoding_runs
                               if r["model"] == name and r["split"] == split and r["setting"] == setting])
                     for name in names]
            print(f"{setting:<11} | " + " | ".join(cells))

    # ------------------------------
    # 7. Cost
    # ------------------------------
    # the RNN captioner of train_gru.py (CNN encoder trained jointly), retrained by train_transformer.py in the same run, so on
    # the same GPU as this script
    with open("results/train_transformer.json") as f:
        cnn_seconds = json.load(f)["summary"]["rnn"]["seconds_per_epoch"]   # one value per seed
    cost = {
        "resnet_parameters": encoder_parameters,
        "feature_extraction_seconds": extract_seconds,   # once, all 8,500 images
        "resnet_seconds_per_epoch": sum(r["seconds_per_epoch"] for r in runs) / len(runs),   # decoder only
        "cnn_joint_seconds_per_epoch": sum(cnn_seconds) / len(cnn_seconds),                  # encoder + decoder, from train_transformer
    }
    print(f"\nResNet-18: {encoder_parameters:,} frozen parameters; features computed once in {extract_seconds:.1f} s; "
          f"{cost['resnet_seconds_per_epoch']:.1f} s per captioner epoch (decoder only)")
    print(f"CNN joint (train_gru settings, retrained by train_transformer.py on this GPU): "
          f"{cost['cnn_joint_seconds_per_epoch']:.1f} s per captioner epoch")

    # ------------------------------
    # 8. Save
    # ------------------------------
    results = {
        "encoder": "torchvision resnet18, ImageNet-1k weights (IMAGENET1K_V1), frozen, fc removed",
        "resolution": RESOLUTION,
        "caption_config": caption_config,
        "batch_size": batch_size,
        "probe": {"optimizer": "adam", "lr": PROBE_LR, "epochs": PROBE_EPOCHS, "patience": PROBE_PATIENCE},
        "seeds": list(SEEDS),
        "cost": cost,
        "runs": runs,   # one dict per seed
        "decoding_runs": decoding_runs,   # one dict per seed, split and decoding setting
    }
    save_results(results, "results/pretrained_encoder.json")


if __name__ == "__main__":
    main()
