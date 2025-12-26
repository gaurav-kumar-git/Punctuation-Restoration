# 📝 Punctuation Restoration using Deep Learning

**Author:** Gaurav Kumar  
**Date:** 27 Nov 2025  

---

## 📌 Overview

Automatic Speech Recognition (ASR) systems typically generate continuous text
without punctuation or capitalization. This significantly reduces readability
and degrades the performance of downstream NLP tasks such as Named Entity
Recognition (NER) and Sentiment Analysis.

This project implements an **automatic punctuation restoration system** using
deep learning. The primary approach leverages a **fine-tuned T5
(Text-to-Text Transfer Transformer)** model to transform raw, unpunctuated text
into grammatically correct, punctuated sentences.

---

## 🚀 Key Features

- **Generative Modeling (Proposed Method)**  
  Uses `t5-base` in a Sequence-to-Sequence (Seq2Seq) framework to rewrite text
  with appropriate punctuation.

- **Baseline Comparisons**
  - **N-Gram Model:** Statistical bigram approach based on conditional
    probabilities.
  - **BERT:** Token-level classification model that predicts punctuation labels
    per word.

- **Synthetic Data Generation**  
  Training pairs are automatically created by removing punctuation and
  lowercasing text to form *(input → target)* pairs.

- **Comprehensive Evaluation**
  - BLEU score for overall text quality
  - Punctuation-specific F1 scores for detailed analysis

---

## 📊 Dataset

The project uses **Mental Health Conversations**, specifically psychologist
responses.

- **Source:** Mental health question–answer conversations  
- **Size:** ~2,134 cleaned samples  
- **Preprocessing:**
  - Removed empty rows and duplicates
  - Filtered responses to 10–300 words
  - **Input:** Lowercased text with all punctuation removed
  - **Target:** Original punctuated text
- **Split:**  
  - 80% Training  
  - 10% Validation  
  - 10% Test  

---

## 🛠️ Model Architecture & Methodology

### 1. Fine-Tuned T5 (Proposed Method)

- **Model:** `t5-base` (~220M parameters)
- **Formulation:** Sequence-to-Sequence text generation
- **Prompt Format:**

- **Training Configuration:**
- Epochs: 5
- Learning Rate: 5e-4
- Mixed Precision (FP16)
- Gradient Accumulation: 8 steps

---

### 2. BERT Baseline

- **Model:** `bert-base-uncased`
- **Approach:** Token Classification
- Each token is assigned a punctuation label
(`O`, `COMMA`, `PERIOD`, `QUESTION`, etc.)

---

### 3. N-Gram Baseline

- **Approach:** Statistical Bigram Model (N = 2)
- Computes the probability of punctuation marks following word sequences

---

## 📉 Results

The generative T5 model significantly outperforms both baseline approaches.

### BLEU Score Comparison

| Model | BLEU Score |
|------|------------|
| N-Gram (Statistical) | 0.6817 |
| BERT (Token Classification) | 0.7357 |
| **Fine-Tuned T5 (Generative)** | **0.8993** |

---

### Punctuation-Specific F1 Scores (T5)

| Punctuation | F1 Score |
|------------|----------|
| Period (.) | 0.9257 |
| Comma (,) | 0.8314 |
| Question (?) | 0.8803 |
| Exclamation (!) | 0.5051 |
| **Overall Average** | **0.7856** |

---

## 💻 Installation & Requirements

Install the required dependencies:

```bash
pip install torch transformers pandas numpy scikit-learn matplotlib seaborn nltk rouge_score