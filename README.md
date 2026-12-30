# Image captioning

We trained neural networks in PyTorch that look at a small photo and describe it in one sentence. An
image encoder turns the photo into numbers, and a text decoder writes the caption one word at a time.
We built two decoders, a GRU and a Transformer, and compared encoders trained from scratch with a
pretrained ResNet-18.

![Eight test photos with the generated caption and a human one. The top four are described correctly, such as "a red double decker bus driving down a street". In the bottom four the model names the wrong object, such as a cat instead of an elephant.](figures/train_gru_examples.png)

*Captions from our CNN and GRU model on test photos. The top row has its best scores and the bottom
row some of its worst mistakes. The photos are 64×64 pixels, as the model sees them.*

Course project by Lourenço Reis, Matilde Silva and Tiago Ferreira (Deep Learning, Instituto Superior
Técnico, 2026/27). The full write-up is in [`report.pdf`](report.pdf).

## Results

| Image encoder | Text decoder | BLEU-4 | Names the right object |
|---|---|---|---|
| CNN, trained by us | GRU | 16.8 ± 0.7 | 56.5% |
| CNN, trained by us | Transformer | 17.4 ± 0.7 | 60.8% |
| ResNet-18, pretrained on ImageNet | GRU | **22.7 ± 0.2** | **82.2%** |

BLEU-4 goes from 0 to 100 and measures how many word sequences a caption shares with five human
captions of the same photo. All scores are on 1000 test photos, averaged over three training runs,
with beam search of size 3.

The encoder made the largest difference. ResNet-18 had already learned from 1.28 million labeled
photos, while our CNN only saw 6500. The Transformer scored slightly above the GRU, by about one
standard deviation. When we trained both again with the same settings, they scored 18.1 and 15.7, so
the order held but the size of the gap is uncertain.

![Two plots with one point per training run. Captioners whose encoder classifies photos better have a higher BLEU-4 and name the right object more often, from the MLP to the CNN to ResNet-18.](figures/pretrained_encoder.png)

*Each point is one trained captioner. Encoders that classify the photos better also lead to better
captions. These scores use greedy decoding, so they are lower than in the table.*

## Where the Transformer looks

The Transformer sees the photo as an 8×8 grid of regions. For each word it writes, it gives every
region a weight, and we can draw those weights over the photo.

![Four test photos, each repeated once per word of its caption, with the regions the model attends to in white. For "cat" and "elephant" the bright area is on the animal.](figures/rerun/train_transformer_attention.png)

For "cat" and "elephant", the brightest area is on the animal. For later words such as "in the
background", the attention moves to the ground and the borders of the photo.

## How it works

1. **Train the encoder to classify.** The CNN has four convolutional blocks and learns to tell the ten
   classes of the dataset apart. It reaches 62% test accuracy, against 31% for a fully connected
   network (MLP) and 27% for a linear model.
2. **Add a decoder and train on captions.** The GRU receives the whole photo as one vector, which
   becomes its first memory. The Transformer has two blocks, and in each one every word attends to the
   words before it and to the 64 regions of the photo.
3. **Write the caption.** Greedy decoding always takes the most likely next word. Beam search keeps the
   best 3 or 5 unfinished sentences at each step, which raised BLEU-4 for every model.

We chose all settings on the validation photos and used the test photos only for the final scores.

## Limits

- When the model mistakes the object, it invents details to match. The elephant above became a cat,
  and the caption then added a window that is not there.
- Captions are generic. With greedy decoding, the GRU model used on average 192 of its 2184 words to
  describe all 1000 test photos.
- The dataset only has photos of ten kinds of animals and vehicles, at 64×64 pixels.

## Run it

You need Python 3.10 or later. A GPU is recommended for training.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python load_data.py                           # downloads the dataset, about 80 MB
python -m experiments.caption_statistics      # a quick check that needs no GPU
```

To repeat every experiment, which takes about two hours on an RTX 4070 Ti:

```bash
./run_all.sh                                  # all experiments, in order
./run_all.sh train_gru compare_decoding       # or only the ones you name
```

Run the commands from the repository root. Each experiment reads the results of earlier ones from
`results/` and overwrites its own. `compare_decoding` also needs the models that `train_gru` saves, which
are not in the repository. Even with the same seeds, scores change a little between runs on a GPU.

## Code

| File | Contents |
|---|---|
| `models.py` | The classifiers, the GRU and Transformer captioners, and the ResNet-18 encoder |
| `captioning.py` | Vocabulary, loss, greedy decoding, beam search and training for the GRU captioner |
| `transformer_captioning.py` | Decoding and training for the Transformer captioner |
| `classification.py` | Training for the classifiers |
| `plots.py` | All figures |

Each script in `experiments/` answers one question:

| Experiment | Question |
|---|---|
| `train_linear`, `train_mlp`, `train_cnn` | How well does each network classify the photos? |
| `mlp_hyperparameters` | What does each setting of the MLP change? |
| `mlp_inductive_bias` | What happens when the photos are shifted or their pixels shuffled? |
| `caption_statistics` | How large should the vocabulary be? |
| `train_gru`, `train_transformer` | How well does each decoder write captions? |
| `compare_encoders` | MLP or CNN, frozen or trained together with the decoder? |
| `compare_decoding` | Greedy decoding or beam search? |
| `pretrained_encoder` | How much does ResNet-18 help? |

`results/`, `logs/` and `figures/` hold the output of the runs behind the scores in the report. We ran
the CNN and Transformer experiments a second time, and their `rerun/` folders hold that output, with the
attention figure above and a test of circular padding.

## Credits

The course staff wrote `data.py`, `load_data.py`, `train.py` and `metrics.py`, which are unchanged. The
MIT license covers our code and not those four files.

The photos and captions are from COCO, in a 64×64 version called
[COCO-Dominant10-64](https://huggingface.co/datasets/M1keR/coco-dominant10-64). The captions are under CC
BY 4.0. Each photo keeps its own Creative Commons license, and some do not allow commercial use.
[`figures/CREDITS.md`](figures/CREDITS.md) lists the photos shown here. The figures use the Latin Modern
fonts, whose license is in `fonts/`.
