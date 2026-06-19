# Breaking the Illusion: Detecting Bangla Hallucinations in Large Language Models

## Overview

This project focuses on hallucination detection in Bangla Large Language Models (LLMs). The research investigates two independent approaches:

1. External verification using semantic similarity, NLI, translation consistency, lexical preservation, self-consistency, and evidence alignment.
2. Internal transformer signal analysis using attention-grounding and logit-lens uncertainty features extracted from LLaMA-3-8B-Instruct.

The work demonstrates that hallucinations are better identified through distributed internal transformer behavior rather than only output-side verification or final-layer confidence.

---

## Objectives

* Evaluate external hallucination verification methods for Bangla.
* Build a judge-assisted and human-validated Bangla QA hallucination dataset.
* Extract attention and logit-based features from all transformer layers.
* Compare multiple machine learning classifiers using internal model signals.
* Analyze which transformer layers contribute most to hallucination detection.

---

## Dataset

* Source Dataset: SQuAD-BN
* Samples: ~3,000 Bangla QA instances
* Model Used: LLaMA-3-8B-Instruct
* Labels:

  * Initial labeling with GPT-OSS 20B
  * Human validation for hallucination classification

---

## Feature Extraction

### Attention Features

* Attention entropy
* Context grounding ratio
* Sink ratio
* Attention concentration
* Head entropy variance

### Logit-Lens Features

* Top-1 token probability
* Vocabulary entropy
* Cross-layer uncertainty tracking

### Total Features

* 429-dimensional feature representation per token

---

## Models Evaluated

* Logistic Regression
* Decision Tree
* KNN
* Random Forest
* XGBoost
* Neural Network (MLP)

---

## Results

| Model               | Accuracy | AUC   |
| ------------------- | -------- | ----- |
| Logistic Regression | 0.770    | 0.793 |
| XGBoost             | 0.770    | 0.814 |
| Neural Network      | 0.755    | 0.817 |

Key findings:

* External verification alone showed weak agreement.
* Final-layer confidence is unreliable for hallucination detection.
* Intermediate transformer layers (especially Layers 13–14) contain the strongest hallucination signals.
* Combining attention and logit features significantly improves performance.

---

## Key Insight

Hallucinations emerge as internal instability patterns before appearing in generated text. Attention grounding drops and entropy variance increases in intermediate transformer layers during hallucinated generation.

---

## Technologies Used

* Python
* PyTorch
* Hugging Face Transformers
* XGBoost
* Scikit-learn
* LLaMA-3-8B-Instruct

---

## Future Work

* Extend to summarization and translation tasks
* Evaluate across additional LLM architectures
* Apply methods to multilingual and low-resource settings
* Explore real-time hallucination monitoring systems

---

## Citation

If you use this work, cite the corresponding IEEE paper.
