<p align="center"><img src="assets/banner.png" width="100%"></p>

# News Headline Generation — T5 vs Seq2Seq LSTM with Attention

Generating a short headline from a news article, with two approaches on the same dataset: a fine-tuned **T5-small** transformer, and a from-scratch **sequence-to-sequence LSTM with Bahdanau attention**.

<p align="center">
  <img width="200" height="200" src=https://github.com/user-attachments/assets/845cedd1-bb88-4b7b-a47c-82b12aca1b6f>
</p>

---

## Overview

| Approach | File | Idea |
|----------|------|------|
| T5-small fine-tuning | `train_t5.py` | A pretrained text-to-text transformer, fine-tuned with the prefix `summarize:` |
| Seq2Seq LSTM + attention | `Seq2Seq_LSTM_Attention.ipynb` | 3-layer LSTM encoder, LSTM decoder, additive attention, trained from scratch |

The LSTM notebook is the original version of this project. It shows how abstractive summarization works from the inside: tokenization, padding, an encoder–decoder, attention, and step-by-step decoding. The T5 script shows the modern approach: transfer learning from a pretrained model, with ROUGE evaluation on a held-out test set.

---

## Pipeline

```mermaid
flowchart LR
    A[news_summary_more.csv<br/>article → headline] --> B[clean · 80/10/10 split]
    B --> T5[t5-small<br/>'summarize: ' prefix]
    B --> LS[Seq2Seq LSTM<br/>+ Bahdanau attention]
    T5 --> F[Seq2SeqTrainer<br/>best by val ROUGE-L]
    F --> E[test ROUGE-1/2/L]
    B --> LEAD[Lead-10 baseline] --> E
    LS --> V[val loss curve]
    style F fill:#6a3fb5,color:#fff
```

---

## Project Structure

```
T5_summarization/
│
├── train_t5.py
├── summarize.py
├── rouge.py
├── config.py
├── attention.py
├── Seq2Seq_LSTM_Attention.ipynb
├── requirements.txt
├── requirements-lstm.txt
├── README.md
│
└── data/
    └── news_summary_more.csv   (download, not stored in the repo)
```

---

## Data

**Inshorts News Summary** (Kaggle, `news_summary_more.csv`): short English news articles (`text`, ~60 words) with a human-written headline (`headlines`, ~10 words). Download it and place it in `data/`.

| Step | Detail |
|------|--------|
| Cleaning | Drop empty rows and duplicate articles |
| Split (T5) | 80% train · 10% validation · 10% test, `random_state=42` |
| Split (LSTM) | 90% train · 10% validation; articles ≤ 55 words, headlines ≤ 15 words |

---

## Method

### T5-small

| Setting | Value |
|---------|-------|
| Base model | `t5-small` (60M parameters) |
| Input | `summarize: <article>`, up to 512 tokens |
| Target | Headline, up to 32 tokens |
| Training | 3 epochs, lr 3e-4, batch 16, best checkpoint by validation ROUGE-L |
| Decoding | Beam search, 4 beams |
| Baseline | **Lead-10**: the first 10 words of the article |

### Seq2Seq LSTM with attention

| Setting | Value |
|---------|-------|
| Encoder | Embedding (110-d) → 3 stacked LSTMs (200 units, dropout 0.4) |
| Decoder | Embedding → LSTM initialized with encoder states |
| Attention | Additive (Bahdanau) attention, `attention.py` |
| Training | RMSprop, sparse categorical cross-entropy, early stopping |

---

## Results

### Seq2Seq LSTM (from the notebook run)

| Epoch | Train loss | Validation loss |
|-------|-----------|-----------------|
| 6 | 3.705 | 3.844 |
| 8 | 3.607 | 3.791 |
| 10 | 3.519 | 3.753 |

Trained on 22,221 article–headline pairs. Validation loss was still falling at epoch 10, so a longer run would likely improve it.

### T5-small (test set)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|---------|---------|---------|
| Lead-10 baseline | run `train_t5.py` | – | – |
| T5-small fine-tuned | run `train_t5.py` | – | – |

`train_t5.py` writes both rows to `results/test_rouge.json`.

---

## Installation & Running

```bash
conda create -n headlines python=3.11 -y
conda activate headlines

pip install -r requirements.txt

python train_t5.py

python train_t5.py --sample 20000 --epochs 2
```

For the LSTM notebook (Keras 2 API): `pip install -r requirements-lstm.txt`.

---

## CLI Runner

```bash
python summarize.py "The Indian cricket team lost an international match ..."

python summarize.py --file article.txt

python summarize.py "..." --model t5-small
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Transformer | Hugging Face Transformers · T5-small |
| Training | `Seq2SeqTrainer` · Datasets |
| Evaluation | ROUGE (`rouge-score`) |
| From-scratch model | TensorFlow / Keras LSTM + custom attention layer |

---

## References

- Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5), 2020
- Bahdanau et al., *Neural Machine Translation by Jointly Learning to Align and Translate*, 2015
- Lin, *ROUGE: A Package for Automatic Evaluation of Summaries*, 2004
