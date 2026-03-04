# Stress Detection from Twitter Data using NLP

A Deep Natural Language Processing (DNLP) project that detects stress from Twitter/social media posts using multiple machine learning and deep learning approaches.

## Overview

This project explores and compares different NLP techniques for binary stress classification on Twitter data. Three distinct approaches are implemented and evaluated:

| Model | Approach | Key Libraries |
|-------|----------|---------------|
| **TF-IDF + Linear SVM** | Classical ML with TF-IDF features | scikit-learn |
| **CNN for Text Classification** | Deep learning with convolutional filters | TensorFlow / Keras |
| **Fine-tuned RoBERTa** | Transformer-based transfer learning | HuggingFace Transformers, PyTorch |

## Dataset

- **Source:** `Twitter_Full.xlsx` — a labeled dataset of Twitter posts
- **Labels:** Binary classification (`0` = No Stress, `1` = Stress)
- **Features used:** Tweet text and hashtags (combined for context-aware classification)

## Project Structure

```
├── DNLP_PBL_TAE_TF_IDF_+_Linear_SVM.ipynb   # TF-IDF + Linear SVM pipeline
├── DNLP_PBL_TAE_CNN_for_text_classification.ipynb  # CNN-based text classifier
├── DNLP_PBL_TAE_Fine_tune_BERT_RoBERTa.ipynb # Fine-tuned RoBERTa model
├── Twitter_Full.xlsx                          # Dataset
├── DNLP PBL TAE_Report.pdf                   # Project report
├── DNLP Research Paper/                       # Reference research papers
│   ├── research_paper1.pdf
│   ├── research_paper2.pdf
│   └── ... (9 papers)
└── README.md
```

## Approaches

### 1. TF-IDF + Linear SVM
- Text preprocessing (lowercasing, URL/mention removal, stopword removal)
- TF-IDF vectorization of combined text and hashtag features
- Linear Support Vector Machine classifier
- Evaluation with classification report and accuracy metrics

### 2. CNN for Text Classification
- Text tokenization and padding with Keras `Tokenizer`
- Word embedding layer + 1D Convolutional layers
- Global max pooling and dense layers with dropout
- Binary classification with Adam optimizer

### 3. Fine-tuned RoBERTa (Transformer)
- Pretrained `roberta-base` model from HuggingFace
- Context-aware input: text + hashtags combined
- Fine-tuned using HuggingFace `Trainer` API
- Confusion matrix and classification report evaluation

## Text Preprocessing Pipeline

All models share a common preprocessing pipeline:
- Lowercasing
- URL, username, and hashtag symbol removal
- Digit and punctuation removal
- Stopword removal (NLTK English stopwords)

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
nltk
openpyxl
tensorflow
torch
transformers
```

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/stress-detection-twitter-nlp.git
   cd stress-detection-twitter-nlp
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn nltk openpyxl tensorflow torch transformers
   ```

3. Open any notebook in Jupyter or Google Colab and run the cells sequentially.

## Results

Each notebook contains inline evaluation metrics including:
- Accuracy scores
- Classification reports (precision, recall, F1-score)
- Confusion matrices (visualized with seaborn heatmaps)

## Authors

DNLP PBL TAE Team

## License

This project is for academic/educational purposes.
