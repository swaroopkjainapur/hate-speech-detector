# Hate Speech Detection using NLP

A machine learning project that classifies tweets as **hate speech**, **offensive language**, or **neither**, comparing classical models with a transformer-based approach.

## Overview

Online platforms need automated ways to flag harmful content. This project builds and compares text classification pipelines on a labeled Twitter dataset, with an emphasis on handling class imbalance and analyzing model errors, since hate speech and merely offensive language are easy to confuse.

## Features

- Text preprocessing pipeline (cleaning, tokenization, stopword removal, lemmatization)
- Feature extraction with TF-IDF (word and character n-grams)
- Baseline models: Logistic Regression, Linear SVM, Naive Bayes
- Fine-tuned transformer model: [BERT / DistilBERT / other]
- Class imbalance handling: [class weights / oversampling]
- Evaluation with precision, recall, F1 and confusion matrices
- Error analysis of misclassified examples
- [Optional] Simple web demo using [Streamlit / Flask] for live predictions

## Dataset

- **Source:** [Davidson et al., "Automated Hate Speech Detection and the Problem of Offensive Language"](https://github.com/t-davidson/hate-speech-and-offensive-language)
- **Size:** about 25,000 labeled tweets
- **Classes:** hate speech, offensive language, neither
- **Note:** the dataset is heavily imbalanced, with offensive language as the majority class. Report macro F1, not just accuracy.

## Project Structure

```
hate-speech-nlp/
├── data/               # raw and processed data (not committed if large)
├── notebooks/          # exploration and experiments
├── src/
│   ├── preprocess.py   # cleaning and tokenization
│   ├── features.py     # TF-IDF and embeddings
│   ├── train.py        # model training
│   ├── evaluate.py     # metrics and plots
│   └── predict.py      # inference on new text
├── app/                # demo application (optional)
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/[your-username]/hate-speech-nlp.git
cd hate-speech-nlp
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Train a model:

```bash
python src/train.py --model logreg
```

Evaluate:

```bash
python src/evaluate.py --model logreg
```

Predict on new text:

```bash
python src/predict.py --text "your sentence here"
```

## Methodology

1. **Preprocessing:** remove URLs, mentions and special characters, lowercase, lemmatize.
2. **Features:** TF-IDF with unigrams to trigrams, plus character n-grams to handle misspellings and obfuscated words.
3. **Models:** baselines first, then a fine-tuned transformer for comparison.
4. **Evaluation:** stratified train/validation/test split, macro-averaged metrics.

## Results

| Model | Accuracy | Macro F1 | Hate-class F1 |
|-------|----------|----------|---------------|
| Logistic Regression | [ ] | [ ] | [ ] |
| Linear SVM | [ ] | [ ] | [ ] |
| Naive Bayes | [ ] | [ ] | [ ] |
| [Transformer] | [ ] | [ ] | [ ] |

[Add a confusion matrix image here: `![Confusion matrix](assets/confusion_matrix.png)`]

## Key Findings

- [Which model performed best and by how much]
- [Which classes were most often confused]
- [What the error analysis showed, such as sarcasm, slang or dialect issues]

## Limitations and Ethical Considerations

- Models trained on this data can reflect annotator bias and may misclassify dialects such as African-American English as offensive.
- Context, sarcasm and reclaimed language are hard for text-only models.
- This system is a research and learning project and should not be used for automated moderation without human review.
- The dataset contains offensive language. Handle it responsibly.

## Future Work

- Multilingual or code-mixed detection (for example Hinglish)
- Context-aware models using conversation threads
- Bias evaluation across dialects and demographic terms
- Deployment as a REST API

## Tech Stack

Python, scikit-learn, NLTK / spaCy, Hugging Face Transformers, Pandas, Matplotlib, [Streamlit / Flask]

## Authors

- [Your name] ([GitHub profile link])
- [Team members, if any]

## Acknowledgements

- Davidson et al. for the dataset
- [Course name], [Institution]

## License

[MIT / Apache 2.0], dataset used under its original license.