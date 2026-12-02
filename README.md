# Input Method RNN

A word-level Chinese input method (next-word suggestion) model built with PyTorch. Given the text typed so far, the model predicts the top 5 most likely next words, similar to the suggestion bar of a phone keyboard.

## Model

```
token ids            [batch, seq_len]          (seq_len = 5)
      │
nn.Embedding(V, 128) → [batch, seq_len, 128]
      │
nn.RNN(128 → 256)    → [batch, seq_len, 256]   1 layer, unidirectional, tanh
      │
last time step       → [batch, 256]
      │
nn.Linear(256, V)    → [batch, V]              logits over the vocabulary
```

`V` is the vocabulary size. Training uses `CrossEntropyLoss` and Adam (lr = 1e-3, 10 epochs, batch size 64). Prediction takes the `topk(5)` of the logits.

## Data

The dialogs come from [Jax-dan/HundredCV-Chat](https://huggingface.co/datasets/Jax-dan/HundredCV-Chat) and are stored in `data/raw/synthesized_.jsonl`. `src/process.py`:

1. extracts every sentence (dropping the `user1：` / `user2：` speaker prefix)
2. splits the sentences 80/20 into train and test
3. builds the vocabulary from the training sentences only, using jieba segmentation plus `<unk>`
4. creates sliding-window samples: 5 token ids as `input`, the next token id as `target`

## Project structure

```
├── data/
│   ├── raw/                 # raw dialog data
│   └── processed/           # train.jsonl / test.jsonl (generated)
├── models/                  # vocab.txt, best.pt (generated)
├── logs/                    # TensorBoard logs (generated)
├── src/
│   ├── config.py            # paths and hyperparameters
│   ├── tokenizer.py         # JiebaTokenizer: vocab building, encoding
│   ├── process.py           # data preprocessing
│   ├── dataset.py           # Dataset / DataLoader
│   ├── model.py             # InputMethodModel (Embedding + RNN + Linear)
│   ├── train.py             # training loop, saves models/best.pt
│   ├── evaluate.py          # Top-1 / Top-5 accuracy on the test set
│   └── predict.py           # interactive prediction in the terminal
└── test/                    # small learning scripts (RNN, pandas json, TensorBoard)
```

## Usage

```bash
pip install -r requirements.txt
cd src
python process.py    # build vocab + train/test sets
python train.py      # train, best model saved to models/best.pt
python evaluate.py   # print top1_acc / top5_acc
python predict.py    # interactive demo, enter q or quit to exit
```

Monitor training with `tensorboard --logdir logs`.
