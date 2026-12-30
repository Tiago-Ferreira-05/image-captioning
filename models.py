"""Image classifiers, the GRU captioner, the Transformer captioner and the pretrained ResNet-18 encoder.

Every classifier maps images of shape (B, C, H, W) to logits of shape (B, n_classes).
MLP and CNN also give their image vector (B, width) through feature_extractor(), the encoder of the captioner.
The captioner maps images and caption ids (B, T) to next-word logits (B, T, vocab_size).
No model applies a softmax, because F.cross_entropy applies it inside the loss.
"""

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

# ==============================
# Image classifiers
# ==============================
class LinearClassifier(nn.Module):
    """Multinomial logistic regression, an MLP with no hidden layer."""

    def __init__(self, input_size, n_classes):
        super().__init__()
        self.flatten = nn.Flatten()  # (B, C, H, W) -> (B, C*H*W)
        self.linear = nn.Linear(input_size, n_classes)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear(x)
        return logits


class MLP(nn.Module):
    """Fully connected hidden layers of the same width, each followed by an activation and dropout, then one
    linear layer to the class scores."""

    def __init__(self, input_size, n_classes, depth, width, activation, dropout):
        super().__init__()
        self.width = width   # size of every hidden layer, so also the length of the image vector
        # activation is a name, so configs print and save as plain text
        activations = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        self.flatten = nn.Flatten()
        layers = []
        size = input_size
        for _ in range(depth):
            layers.append(nn.Linear(size, width))
            layers.append(activations[activation]())
            layers.append(nn.Dropout(dropout))
            size = width   # All hidden layers have the same size
        layers.append(nn.Linear(size, n_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.network(x)
        return logits

    def feature_extractor(self):
        """Return the layers up to the last hidden layer, images (B, C, H, W) -> (B, width).

        They are this model's own layers, not copies: training them changes this model too.
        """
        return nn.Sequential(self.flatten, *self.network[:-1])   # every layer but the class Linear


class CNN(nn.Module):
    """Conv blocks at constant width, then global average pooling and one linear layer.

    Each block halves the height and width, so depth 3 turns 64x64 images into 8x8 feature maps.
    padding_mode is "zeros" (a border of zeros) or "circular" (the image wraps around, as torch.roll does).
    """

    def __init__(self, in_channels, n_classes, depth, width, activation, dropout, padding_mode="zeros"):
        super().__init__()
        self.width = width   # filters per block, so also the length of the image vector
        # activation is a name, so configs print and save as plain text
        activations = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        layers = []
        size = in_channels   # channels coming into the next block
        for _ in range(depth):
            layers.append(nn.Conv2d(size, width, kernel_size=3, padding=1, padding_mode=padding_mode))   # padding 1 keeps H and W
            layers.append(activations[activation]())
            layers.append(nn.Dropout(dropout))
            layers.append(nn.MaxPool2d(2))   # (B, width, H, W) -> (B, width, H/2, W/2)
            size = width
        self.network = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # average over all positions: (B, width, h, w) -> (B, width, 1, 1)
            nn.Flatten(),              # (B, width), where B is the batch size
            nn.Linear(size, n_classes),
        )

    def forward(self, x):
        features = self.network(x)
        logits = self.classifier(features)
        return logits

    def feature_extractor(self):
        """Return the conv blocks, average pooling and flatten, images (B, C, H, W) -> (B, width).

        They are this model's own layers, not copies: training them changes this model too.
        """
        return nn.Sequential(self.network, *self.classifier[:2])   # every layer but the class Linear

    def grid_extractor(self):
        """Return the conv blocks without the last max-pool, images (B, C, H, W) -> grid (B, width, h, w).

        With depth 4, 64x64 images give an 8x8 grid: 64 regions of 8x8 pixels each. The layers are this
        model's own, shared with feature_extractor().
        """
        return self.network[:-1]   # every layer but the last MaxPool2d


# ==============================
# GRU captioner
# ==============================
class Captioner(nn.Module):
    """Image encoder (an MLP or CNN feature_extractor) and GRU decoder; the image vector becomes the GRU's
    first hidden state.

    With frozen=True the encoder's weights never change and it always runs in eval mode, so its dropout
    stays off while the decoder trains.
    """

    def __init__(self, encoder, feature_size, vocab_size, embed_size, hidden_size, frozen=False):
        super().__init__()
        # Encoder, image to the GRU's first hidden state
        self.encoder = encoder                      # images (B, 3, 64, 64) -> image vectors (B, feature_size)
        self.frozen = frozen
        if frozen:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False     # no gradients, so the optimizer cannot change them
        self.init_hidden = nn.Linear(feature_size, hidden_size)   # image vector -> h0

        # Decoder, word ids to next-word scores
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)   # one score per word of the vocabulary

    def train(self, mode=True):
        """Set train or eval mode like nn.Module.train, but keep a frozen encoder in eval mode."""
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def encode_image(self, images):
        """Return h0, shape (1, B, hidden_size), since the GRU wants (layers, B, hidden_size)."""
        features = self.encoder(images)             # (B, feature_size)
        h0 = self.init_hidden(features)             # (B, hidden_size)
        return h0.unsqueeze(0)                      # (1, B, hidden_size)

    def forward(self, images, inputs):
        """Return the scores of the next word at every position, shape (B, T, vocab_size)."""
        h0 = self.encode_image(images)
        x = self.embedding(inputs)                  # (B, T) word ids -> (B, T, embed_size)
        outputs, _ = self.gru(x, h0)                # (B, T, hidden_size), one hidden state per position
        return self.output(outputs)                 # (B, T, vocab_size)


# ==============================
# Transformer captioner
# ==============================
class DecoderBlock(nn.Module):
    """One Transformer decoder block, with the LayerNorm before each part as in GPT-2: causal self-attention
    over the caption, cross-attention from the words to the image regions, and an MLP, each added back to
    its input (residual connection).
    """

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),   # 4 times wider inside, as in the original Transformer and GPT-2
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, causal_mask):
        """Return (x, cross_weights): the words x (B, T, d_model) after the block, and how much each word
        attends to each region, (B, T, n_regions), averaged over the heads.

        memory: the image regions (B, n_regions, d_model). causal_mask: (T, T), True where a word must not
        look (every later word).
        """
        # 1. Each word gathers information from itself and the words before it
        h = self.norm_self(x)
        attended, _ = self.self_attention(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + self.dropout(attended)

        # 2. Each word gathers information from the image regions
        h = self.norm_cross(x)
        attended, cross_weights = self.cross_attention(h, memory, memory)   # queries: words; keys, values: image regions
        x = x + self.dropout(attended)

        # 3. Each word is processed on its own
        x = x + self.mlp(self.norm_mlp(x))
        return x, cross_weights


class TransformerCaptioner(nn.Module):
    """Image encoder (a CNN grid_extractor) and a small Transformer decoder in the style of GPT-2.

    The encoder's grid becomes n_regions region vectors, the memory. In every block each word attends to the
    words before it and to all the regions. forward() works like Captioner.forward(), so its loss and
    training loop work unchanged.
    """

    def __init__(self, encoder, grid_channels, n_regions, vocab_size, d_model, n_heads, n_layers, dropout,
                 max_positions):
        super().__init__()
        # Encoder, image to the memory the words attend to
        self.encoder = encoder                                     # images (B, 3, 64, 64) -> grid (B, grid_channels, h, w)
        self.region_projection = nn.Linear(grid_channels, d_model)
        # without a position per region, cross-attention would see the regions as an unordered set
        self.region_position = nn.Parameter(torch.zeros(1, n_regions, d_model))   # learned, starts at 0

        # Decoder, word ids to next-word scores
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.word_position = nn.Embedding(max_positions, d_model)   # learned, one vector per position, as in GPT-2
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)                          # GPT-2's final LayerNorm
        self.output = nn.Linear(d_model, vocab_size)               # one score per word ("lm_head" in GPT-2)

    def encode_image(self, images):
        """Return the memory, (B, n_regions, d_model): one vector per region of the encoder's grid."""
        grid = self.encoder(images)                       # (B, grid_channels, h, w)
        regions = grid.flatten(2).transpose(1, 2)         # (B, h*w, grid_channels), regions row by row
        return self.region_projection(regions) + self.region_position

    def decode(self, memory, inputs):
        """Return (logits, cross_weights): the next-word scores (B, T, vocab_size) and the last block's
        cross-attention weights (B, T, n_regions), for the attention figure.
        """
        T = inputs.shape[1]
        positions = torch.arange(T, device=inputs.device)                  # 0, 1, ..., T-1
        x = self.dropout(self.embedding(inputs) + self.word_position(positions))   # (B, T, d_model)
        # True above the diagonal: word t never sees words t+1, t+2, ..., the ones it must predict
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=inputs.device), diagonal=1)
        for block in self.blocks:
            x, cross_weights = block(x, memory, causal_mask)
        return self.output(self.norm(x)), cross_weights

    def forward(self, images, inputs):
        """Return the scores of the next word at every position, shape (B, T, vocab_size)."""
        logits, _ = self.decode(self.encode_image(images), inputs)
        return logits


# ==============================
# Pretrained encoder
# ==============================
class PretrainedResNet(nn.Module):
    """ResNet-18 pretrained on ImageNet-1k, without its classification layer: images -> 512 features.

    It has two roles:
    - forward computes the features. Input: images (B, 3, 64, 64) with pixels in [0, 1], upsampled to
      resolution x resolution (ResNet-18 was trained on 224 x 224 images) and normalized with the ImageNet
      statistics. Output: (B, 512), the global-average-pooled features.
    - passed to captioning.run_captioner in place of one of our classifiers, it gives make_captioner what it expects,
      feature_extractor() and width. Since the captioner is trained on the features computed beforehand,
      its encoder is the identity: the ResNet itself is not part of the captioner.
    """

    def __init__(self, resolution=224):
        super().__init__()
        self.net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.net.fc = nn.Identity()   # drop the 1000-class layer: the output is the 512 pooled features
        self.width = 512
        self.resolution = resolution
        # the statistics ImageNet models were trained with (pixels in [0, 1]), one value per RGB channel
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        x = F.interpolate(images, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False)
        return self.net((x - self.pixel_mean) / self.pixel_std)

    def feature_extractor(self):
        """The captioner's encoder: the identity, since its inputs are already the features (B, 512)."""
        return nn.Identity()
