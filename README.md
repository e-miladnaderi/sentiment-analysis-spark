# Sentiment Analysis with Apache Spark

> Large-scale sentiment analysis pipeline using distributed computing and NLP.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-E25A1C?style=flat&logo=apachespark&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Text%20Analysis-blue?style=flat)

---

## Overview

This project implements a scalable sentiment analysis pipeline using Apache Spark for distributed data processing. It classifies text data (e.g., reviews or social media posts) into positive, negative, or neutral sentiments, leveraging Spark's distributed computing capabilities to handle large datasets efficiently.

---

## Features

- Distributed data ingestion and preprocessing with Apache Spark
- Text cleaning pipeline: tokenization, stop-word removal, stemming
- Feature extraction using TF-IDF
- Machine learning classification with Spark MLlib
- Scalable to large text corpora
- Performance evaluation: accuracy, F1-score, confusion matrix

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Apache Spark (PySpark) | Distributed data processing |
| Spark MLlib | ML pipeline and classifiers |
| NLTK | Text preprocessing |
| Pandas | Local data handling |
| Matplotlib / Seaborn | Visualization |

---

## Pipeline

```
Raw Text Data
    ↓
Data Ingestion (Spark)
    ↓
Text Preprocessing (Tokenization, Stop Words, Stemming)
    ↓
Feature Extraction (TF-IDF)
    ↓
Model Training (Spark MLlib)
    ↓
Sentiment Prediction & Evaluation
```

---

## Results

- Achieved strong classification accuracy on large-scale text datasets
- Demonstrated significant performance advantages of distributed processing over single-node approaches

---

## Project Structure

```
sentiment-analysis-spark/
├── data/               # Sample dataset
├── notebooks/          # Jupyter/PySpark notebooks
├── src/                # PySpark scripts
├── requirements.txt
└── README.md
```

---

## Author

**Milad Naderi Beni** - MSc Data Science, University of Naples Federico II
