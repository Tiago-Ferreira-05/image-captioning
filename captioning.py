"""Code shared by the captioning experiments: tokenizer, vocabulary, encode and decode,
the caption loaders, the captioning loss, greedy decoding and beam search, make_captioner, and
run_captioner (one training run of the captioner)."""

import copy
from collections import Counter

import torch
import torch.nn.functional as F

from data import caption_loaders, image_loaders
from metrics import bleu4
from models import Captioner
from train import set_seed, train


# ==============================
# Settings
# ==============================
MIN_COUNT = 5   # words seen fewer times in the training captions become <unk>

# captioner training, the same for every run
EPOCHS = 40       # maximum number of epochs
PATIENCE = 5      # stop after this many epochs without a better validation BLEU-4
GRAD_CLIP = 5.0   # limits the size of one update, a usual safeguard for RNNs
MAX_LEN = 20      # longest caption greedy decoding writes; 99.2% of training captions have at most 20 tokens

# special tokens, always the first ids of the vocabulary
PAD = "<pad>"   # padding, fills short captions up to the longest one in the batch
BOS = "<bos>"   # beginning of sentence, the decoder's first input
EOS = "<eos>"   # end of sentence, the last token of every caption; generating it ends the caption
UNK = "<unk>"   # unknown, replaces every word outside the vocabulary
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3   # their positions in SPECIAL_TOKENS


# ==============================
# Tokenizer and vocabulary
# ==============================
def tokenize(caption):
    """Return caption as a list of lowercase tokens, with every punctuation mark as its own token.

    "A dog, on a Bed." -> ["a", "dog", ",", "on", "a", "bed", "."]
    """
    text = ""
    for char in caption.lower():
        if char.isalnum() or char.isspace():
            text += char
        else:
            text += f" {char} "   # spaces around punctuation, so the split below separates it
    return text.split()   # splits on any whitespace and drops empty strings


def build_vocab(captions, min_count):
    """Return (word_to_id, id_to_word) for the words seen at least min_count times in captions.

    captions: list of N lists of caption strings, e.g. data["train"]["captions"] (training only).
    The special tokens get ids 0 to 3, the kept words follow in alphabetical order.
    """
    counts = Counter()
    for image_captions in captions:        # the 5 captions of one image
        for caption in image_captions:
            counts.update(tokenize(caption))

    words = sorted(word for word, count in counts.items() if count >= min_count)
    id_to_word = SPECIAL_TOKENS + words                               # list: id -> word
    word_to_id = {word: i for i, word in enumerate(id_to_word)}       # dict: word -> id
    return word_to_id, id_to_word


# ==============================
# Captions <-> token ids
# ==============================
def encode(caption, word_to_id):
    """Return caption as token ids: <bos>, one id per token (<unk> if not in the vocabulary), <eos>.

    caption_loaders wants a function of the caption only, so pass it
    lambda caption: encode(caption, word_to_id).
    """
    ids = [word_to_id.get(token, UNK_ID) for token in tokenize(caption)]
    return [BOS_ID] + ids + [EOS_ID]


def decode(ids, id_to_word):
    """Return the tokens of a list (or 1-D tensor) of ids, for BLEU-4 and for printing.

    Stops at the first <eos> and drops <bos> and <pad>; <unk> is kept, so it counts as a wrong word.
    """
    tokens = []
    for i in ids:
        i = int(i)   # a tensor element becomes a plain int
        if i == EOS_ID:
            break
        if i == BOS_ID or i == PAD_ID:
            continue
        tokens.append(id_to_word[i])
    return tokens


# ==============================
# Loaders
# ==============================
def make_caption_loaders(data, word_to_id, batch_size, mean, std):
    """Return (train_loader, val_loader, val_image_loader, test_image_loader) for the captioner.

    train_loader and val_loader give (images, padded caption ids), every image once per caption, for
    training and the loss. val_image_loader and test_image_loader give every image once, in dataset
    order, for writing captions. mean and std normalize the images as the encoder was pretrained
    (None: only scaled to [0, 1]).
    """
    train_loader, val_loader, _ = caption_loaders(
        data,
        lambda caption: encode(caption, word_to_id),   # caption_loaders calls encode with the caption only
        PAD_ID,                                         # number used to fill short captions
        batch_size=batch_size,
        mean=mean, std=std)
    _, val_image_loader, test_image_loader = image_loaders(data, batch_size, mean, std)
    return train_loader, val_loader, val_image_loader, test_image_loader


# ==============================
# Loss
# ==============================
def caption_loss(model, batch):
    """Return the mean cross-entropy over the real tokens of one mini-batch (teacher forcing); <pad> is ignored.

    train() calls it as loss_fn(model, batch).
    """
    images, captions = batch                     # (B, 3, 64, 64), (B, T)
    inputs = captions[:, :-1]                    # (B, T-1): all tokens but the last; starts with <bos>
    targets = captions[:, 1:]                    # (B, T-1): all tokens but the first; the word that should come next
    logits = model(images, inputs)               # (B, T-1, vocab_size)
    vocab_size = logits.shape[-1]
    return F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), ignore_index=PAD_ID)


# ==============================
# Greedy decoding
# ==============================
def greedy_decode(model, images, max_len):
    """Return the generated word ids, shape (B, max_len): at each step the highest-scoring next word.

    The model writes on its own: each chosen word is the input of the next step. Everything after
    the first <eos> is junk, which decode() drops.
    """
    h = model.encode_image(images)                                       # (1, B, hidden_size): the image becomes the starting memory
    word = torch.full((len(images), 1), BOS_ID, device=images.device)   # (B, 1): every caption starts with <bos>
    generated = []
    for _ in range(max_len):
        x = model.embedding(word)          # (B, 1, embed_size): word number -> word vector
        output, h = model.gru(x, h)        # one GRU step; h is the updated memory
        scores = model.output(output)      # (B, 1, vocab_size): a score for every word
        word = scores.argmax(dim=-1)       # (B, 1): the highest-scoring word, fed back in at the next step
        generated.append(word)
    return torch.cat(generated, dim=1)     # (B, max_len)


# ==============================
# Validation loss and generated captions
# ==============================
def mean_caption_loss(model, loader):
    """Return the mean caption_loss over the mini-batches of loader (teacher forcing), for the loss curves."""
    device = next(model.parameters()).device   # the device the model is on
    losses = []
    for images, captions in loader:
        losses.append(caption_loss(model, (images.to(device), captions.to(device))).item())
    return sum(losses) / len(losses)


def generate_captions(model, loader, id_to_word, max_len):
    """Return one generated caption per image of loader, each a list of words (greedy decoding).

    loader must give one item per image, in dataset order: an image loader from image_loaders,
    not a caption loader, which shows every image 5 times.
    """
    device = next(model.parameters()).device
    captions = []
    for images, _ in loader:                                       # the labels are not used
        ids = greedy_decode(model, images.to(device), max_len)     # (B, max_len) word ids
        for row in ids:
            captions.append(decode(row, id_to_word))               # ids -> words, cut at <eos>
    return captions


# ==============================
# Beam search
# ==============================
def beam_search(model, image, beam_size, max_len):
    """Return every finished caption of one image (3, H, W) as a list of (ids, log_prob) pairs.

    The beam keeps the beam_size partial captions with the highest total log-probability. A caption that
    ends in <eos> leaves the beam for the finished list, and the beam shrinks by one, so at most
    beam_size captions finish. ids excludes <bos> and ends in <eos>. If no caption has finished after
    max_len steps, the ones still in the beam count as finished, without <eos>.
    """
    device = image.device
    h = model.encode_image(image.unsqueeze(0))     # (1, 1, hidden_size): one image, one caption so far
    alive = [[]]                                   # the ids of each partial caption, <bos> left out
    alive_log_probs = torch.zeros(1, device=device)   # (n_alive,) total log-probability of each
    finished = []

    for _ in range(max_len):
        # 1. One GRU step for every partial caption at once, as a batch of n_alive
        last_ids = [caption[-1] if caption else BOS_ID for caption in alive]
        x = model.embedding(torch.tensor(last_ids, device=device).unsqueeze(1))   # (n_alive, 1, embed_size)
        output, h = model.gru(x, h)                                               # h (1, n_alive, hidden_size)
        log_probs = F.log_softmax(model.output(output).squeeze(1), dim=-1)        # (n_alive, vocab_size)

        # 2. Total log-probability of every one-word extension, and the best ones over all of them
        totals = alive_log_probs.unsqueeze(1) + log_probs   # (n_alive, vocab_size)
        vocab_size = totals.shape[1]
        n_keep = min(beam_size - len(finished), totals.numel())
        best_totals, best_indices = totals.flatten().topk(n_keep)

        # 3. Finished captions leave the beam, the others carry on from their parent's memory
        new_alive, new_log_probs, parents = [], [], []
        for total, index in zip(best_totals.tolist(), best_indices.tolist()):
            parent, word_id = divmod(index, vocab_size)   # row and column of index in totals
            caption = alive[parent] + [word_id]
            if word_id == EOS_ID:
                finished.append((caption, total))
            else:
                new_alive.append(caption)
                new_log_probs.append(total)
                parents.append(parent)
        if not new_alive:   # beam_size captions have finished
            break
        alive = new_alive
        alive_log_probs = torch.tensor(new_log_probs, device=device)
        h = h[:, parents]   # (1, n_alive, hidden_size), each row the memory of its caption's parent

    if not finished:
        finished = list(zip(alive, alive_log_probs.tolist()))
    return finished


def generate_beam_captions(model, loader, id_to_word, beam_size, max_len):
    """Return (by_log_prob, by_normalized), one caption per image of loader in each, as lists of words.

    One beam search per image gives both. by_log_prob takes the finished caption with the highest total
    log-probability, by_normalized the one with the highest log-probability divided by its length L
    (its tokens, <eos> included). loader gives every image once, as for generate_captions.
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
# One training run of the captioner
# ==============================
def make_captioner(classifier, config, vocab_size, frozen=False):
    """Return a Captioner with classifier's feature_extractor() as encoder and the decoder sizes in config.

    config holds "embed_size" and "hidden_size". The encoder layers are classifier's own, not copies.
    """
    return Captioner(classifier.feature_extractor(), classifier.width, vocab_size,
                     config["embed_size"], config["hidden_size"], frozen=frozen)


def run_captioner(config, seed, classifier, train_loader, val_loader, val_image_loader, id_to_word, val_references,
                  frozen=False):
    """Train a captioner with the settings in config and return (model, history).

    config: "lr", "hidden_size" and "embed_size". classifier: the pretrained MLP or CNN whose
    feature_extractor() becomes the encoder; each run uses a copy, so classifier itself never changes.
    frozen=False trains encoder and GRU together (the encoder is fine-tuned); frozen=True trains only
    the decoder. The epoch with the best validation BLEU-4 is kept. history: the lists "train_loss",
    "val_score" (BLEU-4) and "val_loss", and "best_epoch".
    """
    set_seed(seed)   # fixes the new layers' starting weights and the order train_loader shuffles in
    encoder_source = copy.deepcopy(classifier)   # a copy, so fine-tuning never changes classifier
    model = make_captioner(encoder_source, config, len(id_to_word), frozen=frozen)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=config["lr"])   # a frozen encoder's weights are left out

    val_losses = []   # one validation loss per epoch

    # nested so it can use the loaders; train() calls it after every epoch, in eval mode without gradients
    def val_score_fn(model):
        val_losses.append(mean_caption_loss(model, val_loader))                       # loss, for the curves
        hypotheses = generate_captions(model, val_image_loader, id_to_word, MAX_LEN)   # the model's own captions
        return bleu4(hypotheses, val_references)                                      # picks the best epoch

    history = train(
        model=model,
        optimizer=optimizer,
        loss_fn=caption_loss,
        train_loader=train_loader,
        val_score_fn=val_score_fn,
        epochs=EPOCHS,
        patience=PATIENCE,
        grad_clip=GRAD_CLIP,
        verbose=False,   # the search prints one line per config instead
    )
    history["val_loss"] = val_losses
    return model, history
