"""The Transformer captioner's greedy decoding and beam search,
make_transformer_captioner, and run_transformer_captioner (one training run).

The vocabulary, loaders, loss and training settings are the ones of the GRU captioner, imported from captioning.py, so the
RNN and the Transformer are trained and evaluated the same way.
"""

import copy

import torch
import torch.nn.functional as F

from metrics import bleu4
from models import TransformerCaptioner
from captioning import BOS_ID, EOS_ID, EPOCHS, GRAD_CLIP, MAX_LEN, PATIENCE, caption_loss, decode, mean_caption_loss, tokenize
from train import set_seed, train


# ==============================
# Settings
# ==============================
N_HEADS = 4      # attention heads per attention layer; d_model must be a multiple of it
DROPOUT = 0.2    # in the embeddings, the attention weights and after every residual branch, as in GPT-2
IMAGE_SIZE = 64  # COCO-Dominant10-64 images are 64x64


# ==============================
# Greedy decoding
# ==============================
def greedy_decode(model, images, max_len):
    """Return (ids, weights): the generated word ids (B, max_len) and, for each of them, the last block's
    cross-attention over the regions when it was chosen, (B, max_len, n_regions).

    A Transformer has no memory to carry, so every step runs the decoder on the whole caption so far. The
    image is encoded once. Everything after the first <eos> is junk, which decode() drops.
    """
    memory = model.encode_image(images)                                  # (B, n_regions, d_model), computed once
    words = torch.full((len(images), 1), BOS_ID, device=images.device)  # (B, 1): every caption starts with <bos>
    step_weights = []
    for _ in range(max_len):
        logits, weights = model.decode(memory, words)            # (B, t, vocab_size), (B, t, n_regions)
        next_word = logits[:, -1].argmax(dim=-1, keepdim=True)   # (B, 1): the best word after the last position
        words = torch.cat([words, next_word], dim=1)
        step_weights.append(weights[:, -1])                      # (B, n_regions): where it looked for this word
    return words[:, 1:], torch.stack(step_weights, dim=1)        # <bos> dropped


def generate_captions(model, loader, id_to_word, max_len):
    """Return one greedy caption per image of loader, each a list of words.

    loader must give every image once, in dataset order (an image loader, as for captioning.generate_captions).
    """
    device = next(model.parameters()).device
    captions = []
    for images, _ in loader:                                       # the labels are not used
        ids, _ = greedy_decode(model, images.to(device), max_len)
        for row in ids:
            captions.append(decode(row, id_to_word))               # ids -> words, cut at <eos>
    return captions


# ==============================
# Beam search
# ==============================
def beam_search(model, image, beam_size, max_len):
    """Return every finished caption of one image (3, H, W) as a list of (ids, log_prob) pairs.

    The same search as captioning.beam_search: the beam keeps the beam_size partial captions with the highest
    total log-probability, a caption that ends in <eos> leaves the beam for the finished list, and the beam
    shrinks by one. ids excludes <bos> and ends in <eos>. If none has finished after max_len steps, the ones
    still in the beam count as finished, without <eos>.
    """
    device = image.device
    memory = model.encode_image(image.unsqueeze(0))   # (1, n_regions, d_model)
    alive = [[]]                                      # the ids of each partial caption, <bos> left out
    alive_log_probs = torch.zeros(1, device=device)   # (n_alive,) total log-probability of each
    finished = []

    for _ in range(max_len):
        # 1. The next-word log-probabilities of every partial caption at once, as a batch of n_alive
        #    (all partial captions have the same length, so no padding is needed)
        words = torch.tensor([[BOS_ID] + caption for caption in alive], device=device)    # (n_alive, t)
        logits, _ = model.decode(memory.expand(len(alive), -1, -1), words)                 # (n_alive, t, vocab_size)
        log_probs = F.log_softmax(logits[:, -1], dim=-1)                                   # (n_alive, vocab_size)

        # 2. Total log-probability of every one-word extension, and the best ones over all of them
        totals = alive_log_probs.unsqueeze(1) + log_probs   # (n_alive, vocab_size)
        vocab_size = totals.shape[1]
        n_keep = min(beam_size - len(finished), totals.numel())
        best_totals, best_indices = totals.flatten().topk(n_keep)

        # 3. Finished captions leave the beam, the others carry on
        new_alive, new_log_probs = [], []
        for total, index in zip(best_totals.tolist(), best_indices.tolist()):
            parent, word_id = divmod(index, vocab_size)   # row and column of index in totals
            caption = alive[parent] + [word_id]
            if word_id == EOS_ID:
                finished.append((caption, total))
            else:
                new_alive.append(caption)
                new_log_probs.append(total)
        if not new_alive:   # beam_size captions have finished
            break
        alive = new_alive
        alive_log_probs = torch.tensor(new_log_probs, device=device)

    if not finished:
        finished = list(zip(alive, alive_log_probs.tolist()))
    return finished


def generate_beam_captions(model, loader, id_to_word, beam_size, max_len):
    """Return (by_log_prob, by_normalized), one caption per image of loader in each, as lists of words.

    Ranked as in captioning.generate_beam_captions: by total log-probability, and by log-probability divided by
    the length (tokens, <eos> included).
    """
    device = next(model.parameters()).device
    by_log_prob, by_normalized = [], []
    for images, _ in loader:   # the labels are not used
        for image in images.to(device):
            finished = beam_search(model, image, beam_size, max_len)
            ids, _ = max(finished, key=lambda candidate: candidate[1])
            by_log_prob.append(decode(ids, id_to_word))
            ids, _ = max(finished, key=lambda candidate: candidate[1] / len(candidate[0]))
            by_normalized.append(decode(ids, id_to_word))
    return by_log_prob, by_normalized


# ==============================
# One training run of the Transformer captioner
# ==============================
def longest_input(data):
    """Return the length of the longest decoder input over all splits: <bos> plus the caption's tokens.

    The decoder learns one position vector per input position, so it needs at least this many.
    """
    return 1 + max(len(tokenize(caption)) for split in data.values()
                   for image_captions in split["captions"] for caption in image_captions)


def make_transformer_captioner(classifier, config, vocab_size, max_positions):
    """Return a TransformerCaptioner with classifier's grid_extractor() as encoder and the sizes in config.

    config holds "d_model" and "n_layers". The encoder layers are classifier's own, not copies.
    """
    encoder = classifier.grid_extractor()
    with torch.no_grad():   # one blank image, only to read the grid's size
        grid = encoder(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=next(classifier.parameters()).device))
    _, grid_channels, height, width = grid.shape
    return TransformerCaptioner(encoder, grid_channels, height * width, vocab_size, config["d_model"], N_HEADS,
                                config["n_layers"], DROPOUT, max_positions)


def run_transformer_captioner(config, seed, classifier, train_loader, val_loader, val_image_loader, id_to_word,
                              val_references, max_positions):
    """Train a Transformer captioner with the settings in config and return (model, history).

    The same run as captioning.run_captioner with frozen=False: the encoder (a copy of the pretrained classifier)
    is trained together with the decoder, and the epoch with the best validation BLEU-4 (greedy) is kept.
    config: "lr", "d_model" and "n_layers". history: the lists "train_loss", "val_score" (BLEU-4),
    "val_loss" and "seconds" (per epoch), and "best_epoch".
    """
    set_seed(seed)   # fixes the new layers' starting weights and the order train_loader shuffles in
    encoder_source = copy.deepcopy(classifier)   # a copy, so training never changes classifier
    model = make_transformer_captioner(encoder_source, config, len(id_to_word), max_positions)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    val_losses = []   # one validation loss per epoch

    # nested so it can use the loaders; train() calls it after every epoch, in eval mode without gradients
    def val_score_fn(model):
        val_losses.append(mean_caption_loss(model, val_loader))                       # loss, for the curves
        hypotheses = generate_captions(model, val_image_loader, id_to_word, MAX_LEN)   # the model's own captions
        return bleu4(hypotheses, val_references)                                      # picks the best epoch

    history = train(
        model=model,
        optimizer=optimizer,
        loss_fn=caption_loss,   # the GRU captioner's loss: model(images, inputs) works the same for both captioners
        train_loader=train_loader,
        val_score_fn=val_score_fn,
        epochs=EPOCHS,
        patience=PATIENCE,
        grad_clip=GRAD_CLIP,
        verbose=False,   # the search prints one line per config instead
    )
    history["val_loss"] = val_losses
    return model, history
