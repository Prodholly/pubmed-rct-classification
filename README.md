# Learning to Understand: How Neural Architecture Shapes Scientific Text Comprehension

**A Comparative Study of NLP Architectures for Scientific Discourse Classification**

| | |
|---|---|
| **Course** | APM 527, Deep Neural Networks |
| **Dataset** | PubMed 20k RCT (`armanc/pubmed-rct20k`) |
| **Task** | Sentence-level discourse role classification in medical abstracts |
| **Models** | TF-IDF + LR · MLP · Vanilla RNN · Bidirectional LSTM |

---

## Table of Contents

1. [Abstract](#abstract)
2. [Problem Statement](#problem-statement)
3. [Dataset](#dataset)
4. [Exploratory Data Analysis](#exploratory-data-analysis)
5. [Experimental Setup](#experimental-setup)
6. [Model Architectures](#model-architectures)
   - [TF-IDF + Logistic Regression](#1-tf-idf--logistic-regression-baseline)
   - [MLP](#2-multilayer-perceptron-mlp)
   - [Vanilla RNN](#3-vanilla-recurrent-neural-network-rnn)
   - [Bidirectional LSTM](#4-bidirectional-long-short-term-memory-lstm)
7. [Results](#results)
8. [Discussion](#discussion)
9. [Limitations](#limitations)
10. [Project Structure](#project-structure)
11. [How to Run](#how-to-run)
12. [Requirements](#requirements)

---

## Abstract

This project investigates whether architectural complexity in natural language processing models improves a system's ability to recognize the discourse structure of scientific text. Using the PubMed 20k RCT dataset, I train and evaluate four progressively more sophisticated models on the task of classifying sentences from medical abstracts into five discourse roles: Background, Objective, Methods, Results, and Conclusions.

The results reveal a **non-monotonic relationship** between architectural complexity and performance. The vanilla RNN catastrophically fails due to vanishing gradients, while the Bidirectional LSTM achieves the best performance among all evaluated models. The MLP performs nearly identically to the TF-IDF baseline, suggesting that learned embeddings alone, without sequential modeling, offer minimal benefit on this task. These findings have direct implications for understanding how machine learning systems develop the capacity to interpret the structure of scientific language.

---

## Problem Statement

Scientific communication is structured. Medical research abstracts do not present information randomly, they follow a canonical discourse structure: background, objective, methods, results, conclusions. This structure is so predictable that clinical professionals and literature review systems depend on it to rapidly extract relevant information from thousands of papers.

This project addresses: **can a machine learning model learn to recognize this discourse structure from the text of individual sentences alone?** And more specifically: **does the architectural design of the model determine its capacity to do so?**

This project is organized around three research questions:

- **RQ1:** Can a non-neural, bag-of-words model reliably classify scientific discourse roles?
- **RQ2:** Do learned word embeddings, without sequential modeling, improve over the bag-of-words baseline?
- **RQ3:** Does sequential modeling, processing words in order, improve discourse classification over order-blind approaches?

---

## Dataset

The **PubMed 20,000 Randomized Controlled Trial (RCT)** dataset was introduced by Dernoncourt and Lee (2017) and is one of the most widely used benchmarks for scientific discourse segmentation. It consists of sentences extracted from the abstracts of biomedical RCT papers published on PubMed, each labeled with its discourse role.

Accessed via HuggingFace: [`armanc/pubmed-rct20k`](https://huggingface.co/datasets/armanc/pubmed-rct20k)

| Split | Sentences |
|-------|-----------|
| Train | 176,642 |
| Validation | 29,672 |
| Test | 29,578 |
| **Total** | **235,892** |

### Label Schema

| Label | Meaning | Example |
|-------|---------|---------|
| Background | Context and motivation for the study | *"Knee osteoarthritis is a major cause of disability in older adults."* |
| Objective | The specific aim or hypothesis | *"To investigate the efficacy of low-dose prednisolone in improving pain."* |
| Methods | Study design, participants, interventions | *"Patients were randomized to receive the drug or placebo for 6 weeks."* |
| Results | Quantitative or qualitative findings | *"The treatment group showed significant improvement (p < 0.05)."* |
| Conclusions | Interpretation and implications | *"Low-dose prednisolone is effective for short-term pain relief in knee OA."* |

---

## Exploratory Data Analysis

### Class Distribution

The training set is **significantly imbalanced**. Methods and Results together account for 66% of all training sentences, while Objective, the rarest class, accounts for only 7.8%.

![Class distribution bar chart showing Methods (~59k) and Results (~58k) dominating, followed by Conclusions (~27k), Background (~18k), and Objective (~14k)](notebooks/outputs/figures/class_distribution.png)

| Label | Count | Percentage |
|-------|-------|-----------|
| Methods | 59,281 | 33.6% |
| Results | 57,953 | 32.8% |
| Conclusions | 27,168 | 15.4% |
| Background | 18,402 | 10.4% |
| Objective | 13,838 | 7.8% |

This imbalance was deliberately **not corrected** via resampling or class weighting. The goal is architectural comparison, not building the best possible classifier, and introducing balancing techniques would add a confounding variable. Instead, **macro F1** is used as the primary evaluation metric because it penalizes models equally for poor performance on rare classes.

### Sentence Length Distribution

![Histogram of sentence lengths in words showing a right-skewed distribution peaking around 15-20 words, with a long tail extending to ~300](notebooks/outputs/figures/sentence_length.png)

| Statistic | Value |
|-----------|-------|
| Mean sentence length | 26.7 words |
| Maximum sentence length | 296 words |

The mean of 26.7 words and the long tail (max 296 words) motivated setting `MAX_LEN = 128` tokens for the neural models. This captures the vast majority of sentences without truncation while keeping the sequence length computationally manageable.

**Key EDA takeaways:**
1. Class imbalance favors Methods and Results, so macro F1 is the appropriate primary metric, not accuracy alone.
2. Sentences are short on average, but the long tail means truncation at 128 tokens is a valid tradeoff.
3. The rarest classes (Objective, Background) tend to appear at specific positions within an abstract, hinting that positional/sequential information may be more diagnostic for these classes than word content alone.

---

## Experimental Setup

All models are trained and evaluated under **identical conditions** to ensure that performance differences reflect architectural differences, not experimental artifacts.

### Fixed Across All Models

| Component | Setting |
|-----------|---------|
| Dataset splits | Same train / val / test for all models |
| Optimizer | Adam |
| Epochs | 10 |
| Batch size | 64 |
| Random seed | 42 |
| Evaluation metrics | Test Accuracy + Macro F1 |
| Max sequence length | 128 tokens |

### What Varies

| Component | Varies by model |
|-----------|----------------|
| Architecture | Bag-of-words → embedding → sequential → gated sequential |
| Parameter count | N/A → ~657k → ~665k → ~840k |
| Learning mechanism | Frequency statistics → backprop → BPTT → gated BPTT |
| Word order | Ignored → ignored → sequential → bidirectional |

---

## Model Architectures

### 1. TF-IDF + Logistic Regression (Baseline)

TF-IDF (Term Frequency-Inverse Document Frequency) represents text as a weighted vector of word frequencies. For each word in a sentence, TF-IDF assigns a score that is high when the word appears frequently in that sentence but rarely across all sentences. A Logistic Regression classifier then learns a linear decision boundary in this high-dimensional space.

**Vectorizer:** 10,000 most informative unigrams and bigrams (`ngram_range=(1,2)`)  
**Hyperparameter sweep:** regularization strength `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0, 100.0}` evaluated on validation macro F1

![Line plot of validation macro F1 vs. regularization C on a log scale, showing performance rising sharply from C=0.001, plateauing around C=1.0, then declining slightly at C=100.0](notebooks/outputs/figures/lr_regularization_curve.png)

The model is not sensitive to `C` in the middle range, values from 0.1 to 10.0 produce similar results. **C = 1.0** was selected.

**Fundamental limitation:** TF-IDF has no notion of word order. "The drug was not effective" and "Not the drug was effective" produce identical feature vectors.

---

### 2. Multilayer Perceptron (MLP)

The MLP is the first neural model. It learns dense word representations (embeddings) and combines them through fully connected layers. The key design choice is the **aggregation strategy**: mean pooling averages the embedding vectors across all positions in the sequence to produce a fixed-size vector for classification.

```
Input: sequence of token IDs  →  (batch, 128)
Embedding layer (10000 × 64)  →  (batch, 128, 64)
Mean pooling over sequence     →  (batch, 64)
FC(64 → 128) + ReLU + Dropout →  (batch, 128)
FC(128 → 64) + ReLU + Dropout →  (batch, 64)
FC(64 → 5)                    →  (batch, 5)  logits
```

| Hyperparameter | Value |
|---------------|-------|
| Parameters | 656,901 |
| Embedding dim | 64 |
| Dropout | 0.3 |
| Optimizer | Adam, lr=0.001 |

**What it adds over TF-IDF:** embeddings capture semantic relationships, words that appear in similar contexts get similar representations.  
**Fundamental limitation:** mean pooling is order-blind. The model sees words as an unordered set.

![MLP training curves showing loss (left) and accuracy (right) over 10 epochs; validation loss plateaus after epoch 5 while train loss continues decreasing, indicating mild overfitting](notebooks/outputs/figures/curves_mlp.png)

Validation accuracy peaks at **82.2%** and stays flat after epoch 5. Training loss continues to decrease, indicating the model has extracted most of what it can from mean-pooled representations.

---

### 3. Vanilla Recurrent Neural Network (RNN)

A Recurrent Neural Network processes sequences by maintaining a hidden state updated at each time step. Unlike the MLP, the RNN reads the sentence word by word, in principle carrying information about earlier words into later positions. The final hidden state is used for classification.

```
Input: sequence of token IDs  →  (batch, 128)
Embedding layer (10000 × 64)  →  (batch, 128, 64)
nn.RNN(64 → 128, 1 layer)     →  final hidden: (batch, 128)
Dropout(0.3)
FC(128 → 5)                   →  (batch, 5)  logits
```

| Hyperparameter | Value |
|---------------|-------|
| Parameters | 665,477 |
| Hidden dim | 128 |
| Optimizer | Adam, lr=0.001 |

**The vanishing gradient problem:** The RNN update rule is:

```
h_t = tanh(W_h · h_{t-1} + W_x · x_t + b)
```

Gradients must flow backward through `tanh` across all 128 time steps. Because the derivative of `tanh` lies between 0 and 1, multiplying it 128 times causes gradients to shrink exponentially to zero. The model structurally cannot learn that words at the beginning of a sentence affect its classification.

![RNN training curves showing near-flat loss (remaining around 1.42 to 1.47) and erratic accuracy stuck between 33 to 39% across 10 epochs, consistent with majority-class prediction](notebooks/outputs/figures/curves_rnn.png)

The loss barely moves from 1.459 to 1.424 over 10 epochs, while a model always predicting the majority class would achieve ~1.09 loss. The RNN is not learning to classify discourse roles; it is learning a weak approximation of the class distribution.

---

### 4. Bidirectional Long Short-Term Memory (LSTM)

The LSTM (Hochreiter & Schmidhuber, 1997) was introduced specifically to address the vanishing gradient problem. Instead of a single hidden state, the LSTM maintains both a hidden state and a **cell state**, with three learned gating mechanisms controlling what information is stored, discarded, and passed forward.

**Gating mechanism:**

```
f_t = sigmoid(W_f · [h_{t-1}, x_t] + b_f)        # Forget gate
i_t = sigmoid(W_i · [h_{t-1}, x_t] + b_i)        # Input gate
C_t = f_t * C_{t-1} + i_t * tanh(W_C · [h_{t-1}, x_t] + b_C)  # Cell state
o_t = sigmoid(W_o · [h_{t-1}, x_t] + b_o)        # Output gate
h_t = o_t * tanh(C_t)
```

The cell state `C_t` flows through time with only element-wise multiplication by the forget gate, so gradients can traverse this path without being repeatedly squashed by `tanh`.

**Bidirectionality:** Two LSTMs run simultaneously, one left-to-right and one right-to-left. Their final hidden states are concatenated. This captures discourse cues that appear at either end of a sentence ("To investigate..." at position 1; "...was significantly improved" at the end).

```
Input: sequence of token IDs     →  (batch, 128)
Embedding layer (10000 × 64)     →  (batch, 128, 64)
nn.LSTM(64 → 128, bidirectional) →  forward + backward: (batch, 256)
Dropout(0.3)
FC(256 → 5)                      →  (batch, 5)  logits
```

| Hyperparameter | Value |
|---------------|-------|
| Parameters | 839,941 |
| Hidden dim | 128 per direction (256 concatenated) |
| Optimizer | Adam, lr=0.001 |

![LSTM training curves showing loss decreasing steeply (train from 0.63 to 0.21, val minimum at epoch 4 then rising to 0.58) and accuracy diverging after epoch 4 (train to 92%, val peaking at 84% then declining slightly)](notebooks/outputs/figures/curves_lstm.png)

Two distinct phases emerge:
- **Epochs 1 to 4 (generalization):** validation loss drops from 0.490 to 0.435; validation accuracy rises to **84.2%**.
- **Epochs 5 to 10 (overfitting):** training accuracy reaches 92.2% while validation loss climbs to 0.577. With early stopping at epoch 4, test performance would be higher than reported.

---

## Results

### Overall Performance

| Model | Params | Test Accuracy | Test Macro F1 | Δ vs Baseline (F1) |
|-------|--------|:---:|:---:|:---:|
| TF-IDF + LR | N/A | 81.42% | 0.7436 | ref |
| MLP | 656,901 | 81.25% | 0.7418 | −0.0018 |
| RNN | 665,477 | 37.14% | 0.1745 | −0.5691 |
| LSTM | 839,941 | **82.26%** | **0.7563** | +0.0127 |

### The Architectural Progression

**TF-IDF + LR → MLP: no improvement**  
Adding learned embeddings to a bag-of-words approach produces essentially the same result (81.42% → 81.25%). The representation is richer, but ignoring word order prevents the model from using its added capacity. This directly answers **RQ2**: learned embeddings alone, without sequential modeling, do not improve over the bag-of-words baseline.

**MLP → RNN: catastrophic regression**  
Adding sequential processing via vanilla RNN produces a complete failure (81.25% to 37.14%). This is a theoretical prediction confirmed empirically, as the vanishing gradient problem prevents the RNN from learning meaningful patterns in 128-token sequences. This answers **RQ3** negatively for the vanilla architecture.

**RNN → LSTM: recovery and improvement**  
The LSTM's gating mechanism solves the vanishing gradient problem, producing a model that not only recovers from the RNN's failure but outperforms all previous models (37.14% to 82.26%). This answers **RQ3** affirmatively: sequential modeling *with proper gradient flow* does improve discourse classification.

### Per-Class Analysis

The hardest classes across all successful models are consistently **Objective** and **Background**, the two rarest classes (7.8% and 10.4% of training data), both appearing at the beginning of abstracts and sharing context-setting language that overlaps between categories.

The easiest classes are **Methods** and **Results**, which use highly distinctive vocabulary: procedural terms ("randomized," "administered," "received") for Methods; statistical terms ("significantly," "p-value," "mean difference") for Results.

The LSTM shows the largest improvement on the harder classes, because its bidirectional sequential processing captures positional cues that pure word-content models cannot.

---

## Discussion

**Why mean pooling fails to beat TF-IDF**  
The near-identical performance of MLP and TF-IDF reveals that **word identity is more diagnostic than word semantics** for this task. The word "randomized" almost always indicates a Methods sentence, regardless of synonyms. TF-IDF captures this directly through frequency statistics. The MLP's embeddings learn similar representations but add nothing qualitatively new for this specific classification task.

**Why the RNN fails so completely**  
Three factors compound: (1) gradient squashing across 128 tanh operations; (2) discourse-role cues often appear at the *beginning* of sentences, which the RNN's final hidden state has effectively forgotten; (3) the near-flat training loss (1.459 → 1.424 over 10 epochs) confirms the model is not learning. The LSTM's training loss over the same period drops from 0.634 to 0.215, a 7x steeper improvement, because its cell state bypasses gradient squashing.

**Why the LSTM succeeds and then overfits**  
The LSTM's gating and bidirectionality give it immediate advantages, as it already beats the MLP's final performance after just one epoch. Overfitting after epoch 4 is typical of LSTMs trained without additional regularization beyond dropout. Early stopping at epoch 4 would likely yield 84%+ test accuracy.

---

## Limitations

| Limitation | Notes |
|-----------|-------|
| Fixed 10-epoch protocol | LSTM overfits after epoch 4; early stopping would produce better-reported test results |
| Single random seed (42) | Variance across runs was not measured; small differences (e.g., MLP vs. TF-IDF) may be within noise |
| Class imbalance not corrected | Deliberate for comparability, but all models are partially biased toward Methods/Results |
| Vocabulary cap at 10,000 | Medical text has specialized terminology; a larger vocabulary or subword tokenization could benefit the from-scratch neural models |

---

## Project Structure

```
pubmed-rct-classification/
├── config.py                        # Single source of truth for all hyperparameters
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb                 # Data loading + EDA plots
│   ├── 02_baseline.ipynb            # TF-IDF + LR baseline + C sweep
│   ├── 03_mlp.ipynb                 # MLP classifier
│   ├── 04_rnn_lstm.ipynb            # Vanilla RNN and Bidirectional LSTM
│   ├── 06_comparison.ipynb          # Final metrics, confusion matrices, comparison plots
│   └── outputs/
│       ├── figures/
│       │   ├── class_distribution.png
│       │   ├── sentence_length.png
│       │   ├── lr_regularization_curve.png
│       │   ├── curves_mlp.png
│       │   ├── curves_rnn.png
│       │   └── curves_lstm.png
│       ├── models/
│       │   ├── tfidf_lr.pkl
│       │   ├── mlp.pt
│       │   ├── rnn.pt
│       │   └── lstm.pt
│       └── results/
│           ├── results_log.csv
│           ├── history_mlp.json
│           ├── history_rnn.json
│           └── history_lstm.json
├── src/
│   ├── data_utils.py                # Vocab, Dataset classes, DataLoaders
│   ├── train_utils.py               # Training loop, evaluation, plot_curves
│   └── metrics_utils.py             # Predictions, confusion matrices, logging
└── data/                            # HuggingFace cache (auto-populated on first run)
```

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run notebooks in order (each builds on outputs of the previous)
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_baseline.ipynb
jupyter notebook notebooks/03_mlp.ipynb
jupyter notebook notebooks/04_rnn_lstm.ipynb
jupyter notebook notebooks/06_comparison.ipynb
```

All outputs (figures, saved models, results CSV) are written to `notebooks/outputs/` and are already committed for reproducibility.

---

## Requirements

```
torch
datasets
scikit-learn
numpy
pandas
matplotlib
seaborn
tqdm
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Citation

If you use this project or build on it:

```
Dernoncourt, F., & Lee, J. Y. (2017). PubMed 200k RCT: a dataset for
sequential sentence classification in medical abstracts. Proceedings of
IJCNLP 2017.

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory.
Neural Computation, 9(8), 1735 to 1780.
```
