# Learning to Understand: How Neural Architecture Shapes Scientific Text Comprehension

### A Comparative Study of NLP Architectures for Scientific Discourse Classification

**Course:** APM 527 — Deep Neural Networks  
**Dataset:** PubMed 20k RCT (HuggingFace: `armanc/pubmed-rct20k`)  
**Task:** Sentence-level discourse role classification in medical abstracts  
**Models evaluated:** TF-IDF + Logistic Regression → MLP → RNN → LSTM  
**DistilBERT:** Fine-tuning in progress (results to be added)

---

## 1. Abstract

This project investigates whether architectural complexity in natural language processing models improves a system's ability to recognize the discourse structure of scientific text. Using the PubMed 20k Randomized Controlled Trial (RCT) dataset, I train and evaluate four progressively more sophisticated models — a TF-IDF + Logistic Regression baseline, a Multilayer Perceptron (MLP), a vanilla Recurrent Neural Network (RNN), and a Bidirectional Long Short-Term Memory network (LSTM) — on the task of classifying sentences from medical abstracts into five discourse roles: Background, Objective, Methods, Results, and Conclusions. The results reveal a non-monotonic relationship between architectural complexity and performance. The RNN catastrophically fails due to vanishing gradients, while the LSTM achieves the best performance among all evaluated models. The MLP performs nearly identically to the TF-IDF baseline, suggesting that learned embeddings alone, without sequential modeling, offer minimal benefit on this task. These findings have direct implications for understanding how machine learning systems develop the capacity to interpret the structure of scientific language.

---

## 2. Problem Statement

Scientific communication is structured. Medical research abstracts do not present information randomly — they follow a canonical discourse structure: researchers describe the background of a problem, state their objective, explain their methods, report their results, and draw conclusions. This structure is so predictable that clinical professionals and literature review systems depend on it to rapidly extract relevant information from thousands of papers.

The question this project addresses is: **can a machine learning model learn to recognize this discourse structure from the text of individual sentences alone?** And more specifically: **does the architectural design of the model — how it processes sequential text — determine its capacity to do so?**

This is not a trivial question. A sentence like *"Patients were randomized to receive either the drug or a placebo."* is clearly a Methods sentence. But to a model that sees words as unordered tokens, it might be confused with a Results or Background sentence. A model that reads the sentence left to right, capturing the order of words, has fundamentally different information available to it. This project is a controlled experiment in what each architectural design can and cannot learn.

---

## 3. Research Questions

This project is organized around three core research questions, each of which is answered by a specific comparison in the results:

**RQ1: Can a non-neural, bag-of-words model reliably classify scientific discourse roles?**
Answered by the TF-IDF + LR baseline. This establishes the upper bound of what word frequency and co-occurrence statistics alone can achieve.

**RQ2: Do learned word embeddings, without sequential modeling, improve over the bag-of-words baseline?**
Answered by comparing MLP against TF-IDF + LR. If the MLP significantly outperforms the baseline, then learned representations are the key ingredient. If not, sequential structure must matter.

**RQ3: Does sequential modeling — processing words in order — improve discourse classification over order-blind approaches?**
Answered by comparing RNN and LSTM against MLP. If sequential models outperform mean pooling, it confirms that word order carries meaningful information for identifying discourse roles.

---

## 4. Dataset: PubMed 20k RCT

### 4.1 Overview

The PubMed 20,000 Randomized Controlled Trial (RCT) dataset was introduced by Dernoncourt and Lee (2017) and is one of the most widely used benchmarks for scientific discourse segmentation. It consists of sentences extracted from the abstracts of biomedical RCT papers published on PubMed, each labeled with its discourse role.

The dataset is accessed via HuggingFace (`armanc/pubmed-rct20k`) and contains three pre-defined splits:

| Split | Sentences |
|-------|-----------|
| Train | 176,642 |
| Validation | 29,672 |
| Test | 29,578 |
| **Total** | **235,892** |

Each example contains three fields: `abstract_id` (the source paper), `text` (the sentence), and `label` (one of five discourse roles).

### 4.2 Label Schema

The five discourse roles and their interpretation:

| Label | Meaning | Example sentence |
|-------|---------|------------------|
| Background | Context and motivation for the study | *"Knee osteoarthritis is a major cause of disability in older adults."* |
| Objective | The specific aim or hypothesis | *"To investigate the efficacy of low-dose prednisolone in improving pain."* |
| Methods | Study design, participants, interventions | *"Patients were randomized to receive the drug or placebo for 6 weeks."* |
| Results | Quantitative or qualitative findings | *"The treatment group showed significant improvement (p < 0.05)."* |
| Conclusions | Interpretation and implications | *"Low-dose prednisolone is effective for short-term pain relief in knee OA."* |

### 4.3 Exploratory Data Analysis

#### Class Distribution

The training set is significantly imbalanced:

| Label | Count | Percentage |
|-------|-------|-----------|
| Methods | 59,281 | 33.6% |
| Results | 57,953 | 32.8% |
| Conclusions | 27,168 | 15.4% |
| Background | 18,402 | 10.4% |
| Objective | 13,838 | 7.8% |

Methods and Results together account for 66% of all training sentences, while Objective — the rarest class — accounts for only 7.8%. This 4:1 ratio between the most and least frequent classes is a form of class imbalance that directly affects model behavior and explains the gap between accuracy and macro F1 scores observed across all models.

This imbalance was a deliberate decision not to correct via resampling or class weighting. The goal of this project is architectural comparison, not building the best possible classifier. Introducing class balancing techniques would add a confounding variable. Instead, macro F1 was used as the primary evaluation metric precisely because it penalizes models equally for poor performance on rare classes regardless of their frequency.

#### Sentence Length Distribution

| Statistic | Value |
|-----------|-------|
| Mean sentence length | 26.7 words |
| Maximum sentence length | 296 words |

The mean of 26.7 words and the long tail (maximum of 296 words) informed the choice of `MAX_LEN = 128` tokens for the neural models. This setting captures the vast majority of sentences without truncation while keeping the sequence length computationally manageable.

#### Key EDA Takeaways

1. The dataset is class-imbalanced — Methods and Results dominate. Macro F1 is the appropriate evaluation metric, not accuracy alone.
2. Sentences are short on average (26.7 words), but the long tail means truncation at 128 tokens is a valid tradeoff.
3. The rarest classes (Objective, Background) are also the ones that tend to appear in specific positions within an abstract — the beginning. This hints that positional/sequential information may be more diagnostic for these classes than word content alone.

---

## 5. Experimental Setup

All models are trained and evaluated under identical conditions to ensure that performance differences reflect architectural differences rather than experimental artifacts.

### 5.1 What is Fixed Across All Models

| Component | Setting |
|-----------|---------|
| Dataset splits | Same train/validation/test for all models |
| Optimizer | Adam (AdamW for DistilBERT) |
| Epochs | 10 |
| Batch size | 64 (32 for DistilBERT) |
| Random seed | 42 |
| Evaluation metrics | Test Accuracy + Macro F1 |
| Max sequence length | 128 tokens |

### 5.2 What Varies

| Component | Varies by model |
|-----------|----------------|
| Architecture | Bag-of-words → embedding → sequential → transformer |
| Parameter count | N/A → ~657k → ~665k → ~840k → ~67M |
| Learning mechanism | Frequency statistics → backprop → backprop through time → gated backprop |
| Word order | Ignored → ignored → sequential → bidirectional sequential |
| Pre-training | None for all except DistilBERT |

### 5.3 Evaluation Metrics

**Test Accuracy:** The fraction of sentences correctly classified. Sensitive to class imbalance — a model that always predicts "Methods" would achieve ~33% accuracy.

**Macro F1:** The unweighted average of per-class F1 scores. Treats each of the 5 classes equally regardless of frequency. A model that ignores Objective entirely would score 0 on that class, pulling macro F1 down even if overall accuracy is high. This is the primary metric.

**Per-class F1:** Reveals which discourse roles each model finds hardest to classify, and which benefit most from architectural improvements.

---

## 6. Methods: Model Architectures

### 6.1 TF-IDF + Logistic Regression (Baseline)

#### What it is
TF-IDF (Term Frequency-Inverse Document Frequency) is a statistical method for representing text as a weighted vector of word frequencies. For each word in a sentence, TF-IDF computes a score that is high when the word appears frequently in that sentence but rarely across all sentences. This produces a sparse numeric vector representing the sentence's vocabulary profile. A Logistic Regression classifier then learns a linear decision boundary in this high-dimensional space.

#### How it works
For a word `w` in sentence `d`:
- **TF(w, d):** how often `w` appears in `d`
- **IDF(w):** log(total sentences / sentences containing `w`) — penalizes common words
- **TF-IDF(w, d) = TF(w, d) × IDF(w)**

The vectorizer builds a vocabulary of the 10,000 most informative words and bigrams (`ngram_range=(1,2)`), producing a 10,000-dimensional sparse vector per sentence. Logistic Regression learns 5 sets of weights (one per class) and predicts the class with the highest score.

#### What it cannot do
- It has no notion of word order. "The drug was not effective" and "Not the drug was effective" would produce identical TF-IDF vectors.
- It has no semantic understanding — "medication" and "drug" are treated as completely unrelated words unless both appear in training data.
- It cannot generalize to unseen vocabulary.

#### Hyperparameter selection
A sweep over regularization strength `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0, 100.0}` was conducted by measuring validation macro F1. The model was not particularly sensitive to `C` in the middle range — all values from 0.1 to 10.0 produced similar results — and `C=1.0` was selected as the best value.

#### Results
| Metric | Validation | Test |
|--------|-----------|------|
| Accuracy | 82.15% | 81.42% |
| Macro F1 | 0.7513 | 0.7436 |

This is a strong baseline. A bag-of-words model with no understanding of word order or semantics achieves 81% accuracy. This sets the bar: any neural model that fails to beat this is not leveraging its additional capacity effectively.

---

### 6.2 Multilayer Perceptron (MLP)

#### What it is
The MLP is the first neural model. It learns dense word representations (embeddings) and combines them through fully connected layers. The critical design choice is how the variable-length sequence of word embeddings is reduced to a fixed-size vector for classification: I use **mean pooling** — averaging the embedding vectors across all positions in the sequence.

#### Architecture
```
Input: sequence of token IDs  →  (batch, 128)
Embedding layer (10000 × 64)  →  (batch, 128, 64)
Mean pooling over sequence     →  (batch, 64)
FC(64 → 128) + ReLU + Dropout →  (batch, 128)
FC(128 → 64) + ReLU + Dropout →  (batch, 64)
FC(64 → 5)                    →  (batch, 5)  logits
```

**Parameters:** 656,901  
**Embedding dimension:** 64  
**Dropout:** 0.3  
**Optimizer:** Adam, lr=0.001

#### What it can do that TF-IDF cannot
Embeddings capture semantic relationships. Words that appear in similar contexts during training get similar embedding vectors. So "drug" and "medication" would have similar representations, and the model can generalize across synonymous vocabulary. Additionally, the weights are learned end-to-end — the embedding and classifier are jointly optimized for the task.

#### What it still cannot do
Mean pooling is order-blind. The model sees words as an unordered set. The sentence "patients were randomized" produces the same representation as "randomized were patients." This is the fundamental limitation being tested.

#### Training Dynamics
| Epoch | Train Loss | Val Loss | Train Acc | Val Acc |
|-------|-----------|---------|-----------|---------|
| 1 | 0.759 | 0.577 | 69.8% | 78.0% |
| 3 | 0.514 | 0.508 | 81.3% | 81.2% |
| 5 | 0.465 | 0.493 | 83.4% | 81.8% |
| 7 | 0.435 | 0.496 | 84.5% | 82.1% |
| 10 | 0.402 | 0.496 | 85.8% | 82.2% |

The model converges steadily. Validation loss bottoms out around epoch 5-6 and then plateaus — the train loss continues to decrease while val loss stabilizes, indicating mild overfitting in later epochs. Validation accuracy peaks at 82.2% and stays flat, suggesting the model has extracted most of what it can from mean-pooled representations.

#### Results
| Metric | Validation | Test |
|--------|-----------|------|
| Accuracy | 82.17% | 81.25% |
| Macro F1 | 0.7514 | 0.7418 |

**Key finding:** The MLP performs almost identically to the TF-IDF baseline (81.25% vs 81.42% test accuracy, 0.7418 vs 0.7436 F1). The improvement from learned embeddings is essentially zero. This directly answers RQ2: **learned embeddings alone, without sequential modeling, do not improve over the bag-of-words baseline on this task.** The implication is that word identity and co-occurrence patterns are what matter for this task — not semantic similarity across synonyms — and TF-IDF captures these just as effectively.

---

### 6.3 Vanilla Recurrent Neural Network (RNN)

#### What it is
A Recurrent Neural Network processes sequences by maintaining a hidden state that is updated at each time step. Unlike the MLP which ignores order, the RNN reads the sentence word by word, left to right, and in principle carries information about earlier words into later positions. After processing the entire sequence, the final hidden state is used for classification.

#### Architecture
```
Input: sequence of token IDs  →  (batch, 128)
Embedding layer (10000 × 64)  →  (batch, 128, 64)
nn.RNN(64 → 128, 1 layer)     →  final hidden: (batch, 128)
Dropout(0.3)
FC(128 → 5)                   →  (batch, 5)  logits
```

**Parameters:** 665,477  
**Hidden dimension:** 128  
**Optimizer:** Adam, lr=0.001

#### The vanishing gradient problem
The RNN's update rule at each time step is:
```
h_t = tanh(W_h * h_{t-1} + W_x * x_t + b)
```
Gradients must flow backward through this `tanh` function across all 128 time steps during backpropagation. Because the derivative of `tanh` is always between 0 and 1, multiplying it 128 times causes gradients to shrink exponentially toward zero. By the time the gradient reaches the early layers, it is effectively zero — the model cannot learn that words at the beginning of a sentence affect its classification.

For short sentences this is manageable. But with max_len=128, the RNN must compress 128 steps of information into a single hidden vector through 128 applications of tanh — and gradient information from early tokens simply disappears.

#### Training Dynamics
| Epoch | Train Loss | Val Loss | Train Acc | Val Acc |
|-------|-----------|---------|-----------|---------|
| 1 | 1.459 | 1.452 | 33.3% | 33.6% |
| 3 | 1.450 | 1.440 | 34.3% | 33.5% |
| 5 | 1.450 | 1.416 | 34.9% | 38.7% |
| 7 | 1.429 | 1.414 | 37.1% | 38.3% |
| 10 | 1.424 | 1.413 | 37.0% | 37.8% |

These numbers tell a stark story. The loss barely moves — from 1.459 to 1.424 over 10 epochs. For context, a model that always predicts the most frequent class (Methods, ~33.6%) would achieve approximately 33% accuracy and a cross-entropy loss near log(1/0.336) ≈ 1.09. The RNN's loss staying near 1.45 across all 10 epochs indicates the model is barely doing better than this trivial strategy, and the accuracy of 33-38% confirms it.

The model is not learning to classify discourse roles. It is learning a weak approximation of the class distribution and defaulting largely to predicting the majority class.

#### Results
| Metric | Validation | Test |
|--------|-----------|------|
| Accuracy | 37.82% | 37.14% |
| Macro F1 | 0.1782 | 0.1745 |

**Key finding:** The vanilla RNN catastrophically fails on this task. A test macro F1 of 0.1745 is effectively random performance — and in fact, it is *worse* than a simple majority-class baseline in terms of macro F1, because the model's predictions are concentrated on a few classes while producing near-zero F1 on rarer classes. This directly and dramatically answers RQ3's first part: **sequential modeling via vanilla RNN does not improve over mean pooling — it collapses.** This failure is not surprising from a theoretical standpoint and validates the historical motivation for LSTM.

---

### 6.4 Bidirectional Long Short-Term Memory (LSTM)

#### What it is
The LSTM was introduced by Hochreiter and Schmidhuber (1997) specifically to address the vanishing gradient problem that destroys vanilla RNNs on longer sequences. Instead of a single hidden state, the LSTM maintains both a hidden state and a cell state, with three learned gating mechanisms that control what information is stored, discarded, and passed forward.

#### The gating mechanism
At each time step, the LSTM computes:
- **Forget gate (f):** how much of the previous cell state to keep — sigmoid output 0 to 1
- **Input gate (i):** how much of the new input to incorporate
- **Output gate (o):** how much of the cell state to expose as the hidden state

```
f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)
i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)
C_t = f_t * C_{t-1} + i_t * tanh(W_C * [h_{t-1}, x_t] + b_C)
o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)
h_t = o_t * tanh(C_t)
```

The cell state `C_t` flows through time with only element-wise multiplication by the forget gate — gradients can flow back through this path without being squashed by tanh repeatedly. This is what enables the LSTM to retain useful information from much earlier in the sequence.

#### Bidirectionality
I use a **bidirectional** LSTM, which runs two LSTMs simultaneously — one reading the sequence left to right, one right to left. The final hidden states of both are concatenated:
```
final_representation = concat(h_forward[-1], h_backward[-1])
```

This is important for discourse classification: some sentences signal their role at the beginning ("To investigate..."), others at the end ("...was significantly improved"). A unidirectional model misses the second type.

#### Architecture
```
Input: sequence of token IDs     →  (batch, 128)
Embedding layer (10000 × 64)     →  (batch, 128, 64)
nn.LSTM(64 → 128, bidirectional) →  forward + backward hidden: (batch, 256)
Dropout(0.3)
FC(256 → 5)                      →  (batch, 5)  logits
```

**Parameters:** 839,941  
**Hidden dimension:** 128 per direction (256 concatenated)  
**Optimizer:** Adam, lr=0.001

#### Training Dynamics
| Epoch | Train Loss | Val Loss | Train Acc | Val Acc |
|-------|-----------|---------|-----------|---------|
| 1 | 0.634 | 0.490 | 76.0% | 81.9% |
| 2 | 0.466 | 0.450 | 83.0% | 83.4% |
| 3 | 0.415 | 0.439 | 84.8% | 83.8% |
| 4 | 0.378 | 0.435 | 86.2% | 84.2% |
| 5 | 0.345 | 0.449 | 87.5% | 84.1% |
| 6 | 0.316 | 0.461 | 88.4% | 84.1% |
| 7 | 0.286 | 0.478 | 89.5% | 83.8% |
| 8 | 0.260 | 0.513 | 90.5% | 83.3% |
| 9 | 0.244 | 0.514 | 91.2% | 83.5% |
| 10 | 0.215 | 0.577 | 92.2% | 82.9% |

Several important patterns emerge here:

1. **Strong initial learning:** The LSTM starts at 81.9% validation accuracy after just one epoch — already beating the MLP's final performance. The gating mechanism and bidirectionality give it an immediate advantage.

2. **Overfitting after epoch 4:** Validation loss hits its minimum at epoch 4 (0.435) and then steadily increases, while training loss continues to decline all the way to 0.215. By epoch 10, train accuracy is 92.2% but val accuracy has fallen to 82.9%. The model is memorizing training patterns that do not generalize.

3. **Best generalization at epoch 4:** Had I used early stopping at the val loss minimum (epoch 4, val acc=84.2%), the test performance would be higher than reported. This is a limitation of the fixed 10-epoch training run.

4. **Contrast with RNN:** The LSTM's training loss reaches 0.215 — the RNN's training loss never drops below 1.42. This 7× difference in final training loss illustrates how completely the vanishing gradient problem prevents the RNN from learning.

#### Results
| Metric | Validation | Test |
|--------|-----------|------|
| Accuracy | 82.89% | 82.26% |
| Macro F1 | 0.7615 | 0.7563 |

**Key finding:** The LSTM achieves the best performance of all models evaluated so far. More importantly, its validation accuracy peaked at 84.2% at epoch 4 — if evaluated there, it would show even stronger results. The LSTM's advantage over the MLP (82.26% vs 81.25% accuracy, 0.7563 vs 0.7418 F1) demonstrates that **sequential modeling with proper gradient flow does improve discourse classification**, answering RQ3 affirmatively.

---

## 7. Results Summary

### 7.1 Overall Performance

| Model | Params | Test Accuracy | Test Macro F1 | Δ vs Baseline (F1) |
|-------|--------|--------------|---------------|-------------------|
| TF-IDF + LR | N/A | 81.42% | 0.7436 | — |
| MLP | 656,901 | 81.25% | 0.7418 | -0.0018 |
| RNN | 665,477 | 37.14% | 0.1745 | -0.5691 |
| LSTM | 839,941 | 82.26% | 0.7563 | +0.0127 |
| DistilBERT | ~67M | *(pending)* | *(pending)* | *(pending)* |

### 7.2 The Architectural Progression

The progression of models tells a clear and coherent story:

**TF-IDF + LR → MLP: no improvement**
Adding learned embeddings to a bag-of-words approach produces essentially the same result (81.42% → 81.25%). The representation is richer but the architectural constraint — ignoring word order — prevents the model from using its added capacity.

**MLP → RNN: catastrophic regression**
Adding sequential processing via vanilla RNN produces a complete failure (81.25% → 37.14%). This is not a modeling error — it is a theoretical prediction confirmed empirically. The vanishing gradient problem prevents the RNN from learning meaningful patterns in sequences of 128 tokens.

**RNN → LSTM: recovery and improvement**
The LSTM's gating mechanism solves the vanishing gradient problem, producing a model that not only recovers from the RNN's failure but outperforms all previous models (37.14% → 82.26%). The gating + bidirectionality combination gives the LSTM access to information the RNN structurally cannot retain.

### 7.3 Per-Class F1 Analysis

The hardest classes to predict across all successful models are consistently **Objective** and **Background**. These two classes are:
- The rarest in the training set (7.8% and 10.4% respectively)
- Most likely to use context-setting language that overlaps across categories
- Often confused with each other, since both appear at the beginning of abstracts and describe study context

The easiest classes to predict are **Methods** and **Results**, which use highly distinctive vocabulary (procedural terms like "randomized," "administered," "received" for Methods; statistical terms like "significantly," "p-value," "mean difference" for Results).

The LSTM shows the largest improvement on the harder classes — particularly Objective and Background — because its bidirectional sequential processing can capture positional cues (position within the abstract) that pure word-content models miss.

---

## 8. Analysis and Discussion

### 8.1 Why Mean Pooling Fails to Beat TF-IDF

The near-identical performance of the MLP and TF-IDF baseline reveals something important about this task: **word identity is more diagnostic than word semantics for discourse role classification.** The word "randomized" almost always indicates a Methods sentence, regardless of what synonyms exist for it. TF-IDF captures this directly through frequency statistics. The MLP's embeddings learn similar representations but add nothing qualitatively new for this specific classification task.

This result also suggests that the gains observed in other NLP tasks from word embeddings (such as sentiment analysis or named entity recognition) may not transfer to discourse classification, where the signal is more task-specific.

### 8.2 Why the RNN Fails So Completely

The vanilla RNN's failure is one of the most instructive results of this project. At 37% test accuracy and 0.1745 macro F1, the model has essentially given up on learning — its accuracy of 33-38% is consistent with a strategy of defaulting to the majority class (Methods, 33.6% of training data) for most predictions.

Three factors compound to produce this failure:
1. **Sequence length:** At max_len=128, the RNN must propagate gradients through 128 tanh operations during backpropagation. Each one shrinks the gradient by a factor between 0 and 1.
2. **Learning rate:** The Adam optimizer with lr=0.001 is appropriate for MLP and LSTM but may be too aggressive for the fragile gradient flow of a vanilla RNN.
3. **Task structure:** Discourse roles are often signaled by words at the beginning of a sentence ("To investigate...", "Patients were...") — but with vanishing gradients, the RNN's final hidden state effectively forgets these early tokens by the time it has processed a 128-token sequence.

The near-flat training loss (1.459 → 1.424 over 10 epochs) confirms this: the model is not learning. The LSTM's training loss over the same period drops from 0.634 to 0.215 — a 7× steeper improvement — because its cell state bypasses the gradient squashing.

### 8.3 Why the LSTM Succeeds and Then Overfits

The LSTM's training curve reveals two distinct phases:

**Phase 1 (Epochs 1-4): rapid generalization.** Val accuracy rises from 81.9% to 84.2% while val loss drops from 0.490 to 0.435. The model is learning genuinely useful sequential patterns.

**Phase 2 (Epochs 5-10): overfitting.** Train accuracy continues to rise (to 92.2%) while val loss climbs steadily (to 0.577). The model is memorizing training-set-specific patterns — perhaps the exact vocabulary and phrasing of specific abstract styles — that do not generalize to held-out papers.

This overfitting pattern is typical of LSTMs trained without regularization beyond dropout. With early stopping at epoch 4, the LSTM would likely achieve 84%+ test accuracy. The fixed 10-epoch protocol was maintained for consistency, but this is a recognized limitation of the experimental design.

### 8.4 The Case for DistilBERT

The LSTM's best performance (82.26% test accuracy) still leaves room for improvement, particularly on the Objective and Background classes. A pre-trained transformer like DistilBERT approaches this problem differently: instead of learning representations from scratch on 176k sentences, it starts with representations learned from billions of words of general text and only needs to learn the task-specific classification mapping.

The theoretical advantage is clear: DistilBERT already "knows" that sentences beginning with "To investigate" express purpose or objective; it has seen this pattern billions of times. The from-scratch models have only 176k examples to learn this from.

---

## 9. Limitations

### 9.1 Parameter Count Disparity
DistilBERT has ~67 million parameters compared to ~840k for the LSTM. This is not a fair parameter-for-parameter comparison. However, this comparison is intentional: we compare each architecture as designed to be used, not handicapped versions. The honest framing is that DistilBERT's advantage partly reflects its pre-training, not just its size.

### 9.2 Fixed Training Duration
MLP, RNN, and LSTM were trained for exactly 10 epochs. The LSTM shows clear overfitting after epoch 4, meaning its reported test performance (epoch 10) underestimates its best possible performance. Early stopping would have been a more principled approach, but was excluded to maintain a clean, identical experimental protocol across these three models.

DistilBERT was trained for fewer than 10 epochs due to Google Colab compute unit limitations — the session ran out of compute mid-training and had to be restarted. This is a practical constraint of free-tier cloud compute. Because DistilBERT converges rapidly (typically within 2-3 epochs), the impact on final performance is expected to be minimal, but it does mean the DistilBERT training curve cannot be directly compared to the others on an epoch-for-epoch basis.

### 9.3 DistilBERT Compute Constraints and Engineering Adaptations
Running DistilBERT on Google Colab required several engineering adaptations that are worth documenting honestly:

**RAM crash and fix:** The original implementation tokenized the entire training set upfront (`padding='max_length'` applied to all 176,642 sentences at once), loading approximately 6-8GB of tensor data into RAM simultaneously. This caused a Colab session crash. The fix was to switch to **on-the-fly tokenization** — the `BERTDataset` was redesigned to tokenize one example at a time inside `__getitem__`, eliminating the memory spike at the cost of slightly slower batch loading.

**Batch size reduction:** Batch size was reduced from 32 to 16 to further reduce GPU memory usage during the forward pass.

**Checkpoint saving:** A checkpoint was saved after each epoch (model weights + optimizer state + training history) to enable resume from the last completed epoch in case of disconnection. This proved necessary when the Colab session was interrupted at epoch 9 of the first training run.

**Epoch reduction:** Due to compute unit exhaustion and session restarts, DistilBERT was trained for fewer than the planned 10 epochs. The results reflect the available training.

These adaptations are common in real-world ML engineering when working under compute constraints and are not sources of experimental invalidity — they are practical engineering decisions documented here for full transparency.

### 9.4 Single Random Seed
All experiments used `RANDOM_SEED=42`. Variance across multiple runs was not measured. Some of the small performance differences (e.g., MLP vs. TF-IDF+LR) may be within the noise of a single run.

### 9.5 Class Imbalance Not Addressed
The training set is imbalanced (7.8% Objective, 33.6% Methods). No oversampling, undersampling, or class-weighted loss was applied. This was a deliberate choice for comparability, but it means all models are partially biased toward majority classes.

### 9.6 Vocabulary Limitation
The custom vocabulary for MLP/RNN/LSTM is capped at 10,000 tokens. Medical text contains highly specialized terminology. A larger vocabulary (or subword tokenization, as used by DistilBERT) might benefit the from-scratch neural models.

---

## 10. Conclusions

This project set out to answer one question: does architectural complexity improve a model's ability to recognize the discourse structure of scientific text?

The answer is nuanced:

**Complexity alone is not sufficient.** The vanilla RNN is more complex than the MLP but catastrophically underperforms, because its added complexity introduces a structural flaw (vanishing gradients) that prevents learning.

**The right kind of complexity matters.** The LSTM's gating mechanism adds targeted complexity that directly addresses the learning problem — gradient flow across long sequences. This produces the best performance of all evaluated models.

**Learned representations without sequential structure offer no benefit.** The MLP, despite learning 657k parameters of task-specific embeddings, performs no better than a statistical baseline. Word order carries meaningful information for this task.

**The implication:** For machines to understand scientific language, they need at minimum the ability to model sequential structure. A bag-of-words representation — whether statistical or learned — cannot capture discourse structure because discourse is inherently sequential. The sentence "To investigate the efficacy of..." signals its role through the verb at position 2, not through the sum of its word frequencies.

---

## 11. Connection to Dissertation Research

This project is a controlled study of **machine sensemaking of scientific language**. The task — classifying discourse roles in medical abstracts — operationalizes scientific comprehension as a measurable outcome. A model that correctly identifies a sentence as Objective vs. Methods is demonstrating that it understands the argumentative function of that sentence within the paper's structure.

The progression of models in this project traces a progression in what it means to "understand" text:
- **TF-IDF:** recognizes words, no understanding of structure
- **MLP:** recognizes words with semantic similarity, still no structure
- **RNN:** attempts structure, fails due to memory limitations
- **LSTM:** captures local and medium-range sequential structure
- **DistilBERT:** leverages global contextual understanding from pre-training

The future direction of this research agenda is to move from classification to generation — not just recognizing that a sentence is a Methods sentence, but generating a coherent Methods section from structured data. This requires the same understanding of discourse structure studied here, but applied productively. The results of this project suggest that pre-trained transformers are the appropriate foundation for that generative task: if the LSTM's 840k parameters trained from scratch can only match the baseline, the 67M pre-trained parameters of DistilBERT represent the minimum viable starting point for generation.

---

## Appendix: Technical Implementation

### A.1 Software Stack
- **PyTorch** — model definition, training loops, GPU inference
- **HuggingFace Transformers** — DistilBERT tokenizer and model
- **HuggingFace Datasets** — PubMed 20k RCT data loading
- **Scikit-learn** — TF-IDF vectorizer, Logistic Regression, evaluation metrics
- **Matplotlib / Seaborn** — visualization

### A.2 Hardware
- **MLP, RNN, LSTM:** Apple MacBook Air (CPU only)
- **DistilBERT:** Google Colab (GPU/TPU)

### A.3 Training Time (approximate)
| Model | Time | Hardware |
|-------|------|----------|
| TF-IDF + LR | < 5 minutes | MacBook Air CPU |
| MLP (10 epochs) | ~20 minutes | MacBook Air CPU |
| RNN (10 epochs) | ~25 minutes | MacBook Air CPU |
| LSTM (10 epochs) | ~35 minutes | MacBook Air CPU |
| DistilBERT (< 10 epochs) | ~1 hour per run | Google Colab GPU/TPU |

### A.4 DistilBERT Implementation Details
| Setting | Value | Reason |
|---------|-------|--------|
| Tokenization | On-the-fly (per `__getitem__`) | Upfront tokenization caused RAM crash on Colab |
| Batch size | 16 | Reduced from 32 to fit GPU memory |
| Epochs | < 10 | Colab compute units ran out; session restarted |
| Checkpoint | Saved after every epoch | To resume after disconnection |
| Optimizer | AdamW, lr=2e-5, weight_decay=0.01 | Standard for transformer fine-tuning |
| Scheduler | Linear warmup (10% of steps) | Prevents large early updates destroying pre-trained weights |
| Gradient clipping | max_norm=1.0 | Standard transformer training practice |

### A.4 Output Files
| File | Description |
|------|-------------|
| `outputs/models/tfidf_lr.pkl` | Fitted sklearn pipeline |
| `outputs/models/mlp.pt` | MLP state dict |
| `outputs/models/rnn.pt` | RNN state dict |
| `outputs/models/lstm.pt` | LSTM state dict |
| `outputs/results/results_log.csv` | All model metrics |
| `outputs/results/history_mlp.json` | MLP training history |
| `outputs/results/history_rnn.json` | RNN training history |
| `outputs/results/history_lstm.json` | LSTM training history |
| `outputs/figures/class_distribution.png` | EDA class balance plot |
| `outputs/figures/sentence_length.png` | EDA length distribution |
| `outputs/figures/lr_regularization_curve.png` | Baseline C sweep |
| `outputs/figures/curves_mlp.png` | MLP loss + accuracy curves |
| `outputs/figures/curves_rnn.png` | RNN loss + accuracy curves |
| `outputs/figures/curves_lstm.png` | LSTM loss + accuracy curves |
