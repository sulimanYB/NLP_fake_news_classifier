# Fake News Classification Using Classical NLP

## Project Overview

This project investigates classical Natural Language Processing (NLP) techniques for classifying news articles as fake or real using Multinomial Naive Bayes.

Two text representation techniques are compared:

- Bag-of-Words (CountVectorizer)
- Term Frequency-Inverse Document Frequency (TF-IDF)

The project explores the impact of feature representation and hyperparameter optimisation on classification performance.

## Dataset

The original dataset contains 6,335 news articles.

Following data quality checks and duplicate removal:

- Unique articles: 6,060
- Training samples: 4,060
- Test samples: 2,000
- Fake articles: 3,071
- Real articles: 2,989

The dataset is approximately balanced.

## Methodology

- Exploratory data analysis and data cleaning
- Stratified train-test splitting
- Sparse text feature extraction
- Multinomial Naive Bayes classification
- Hyperparameter tuning using GridSearchCV
- Stratified five-fold cross-validation
- Scikit-learn pipelines to prevent vectorisation-related data leakage
- Model evaluation and interpretation

## Results

| Feature Representation | Configuration | Alpha | Test Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Bag-of-Words | Baseline | 1.00 | 88.60% | 0.8859 |
| Bag-of-Words | Tuned | 0.05 | 89.55% | 0.8955 |
| TF-IDF | Baseline | 1.00 | 82.90% | 0.8256 |
| TF-IDF | Tuned | 0.01 | **91.00%** | **0.9100** |

The optimised TF-IDF model achieved the best cross-validation accuracy of 89.53% and test accuracy of 91.00%.

Hyperparameter optimisation improved TF-IDF test accuracy by 8.10 percentage points.

## Hyperparameter Optimisation

![Alpha tuning](images/alpha_tuning.png)

## Confusion Matrix Comparison

![Confusion matrices](images/confusion_matrices.png)

## Model Interpretation

The difference in learned feature log-probabilities was used to identify the terms most strongly associated with each class.

![Discriminative terms](images/discriminative_terms.png)

## Limitations

- Classical text representations do not explicitly capture semantic context or word order.
- The classifier may learn source-specific vocabulary, topics and writing styles rather than factual accuracy.
- Generalisation to unfamiliar news sources and different time periods has not been established.
- The model is not an independent fact-checking system.

## Project Structure

```
NLP_fake_news_classifier/
├── data/
│   └── fake_or_real_news.csv
├── images/
│   ├── alpha_tuning.png
│   ├── confusion_matrices.png
│   └── discriminative_terms.png
├── notebooks/
│   └── fake_news_classifier.ipynb
├── README.md
└── requirements.txt
```

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Installation

```bash
conda create -n fake-news-nlp python=3.11 -y
conda activate fake-news-nlp
pip install -r requirements.txt
```

Open `notebooks/fake_news_classifier.ipynb` in VS Code, select the appropriate Python environment and run all cells.