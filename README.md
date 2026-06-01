# Fake News Detection Using Machine Learning

## 📖 Introduction

Fake News Detection is a Machine Learning-based project developed to identify whether a news article is genuine or fake based on its textual content.

The project applies Natural Language Processing (NLP) techniques and Machine Learning algorithms to analyze news articles and classify them as either **Fake News** or **Real News**.

This project was developed as my **First-Year Engineering Mini Project**, demonstrating the practical application of Python, Data Science, Machine Learning, and Text Processing techniques.

---

## 🎯 Objectives

* Detect fake and misleading news articles.
* Apply Machine Learning techniques to real-world problems.
* Learn text preprocessing and feature extraction.
* Compare the performance of multiple classification algorithms.
* Build a practical NLP-based application.

---

## ⚙️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Regular Expressions (re)
* TF-IDF Vectorization

---

## 🧠 Machine Learning Algorithms

The project implements and compares:

1. Logistic Regression
2. Decision Tree Classifier

---

## 📊 Project Workflow

### 1. Data Collection

The model is trained using two datasets:

* Fake News Dataset
* True News Dataset

### 2. Data Preprocessing

The following preprocessing steps are applied:

* Convert text to lowercase
* Remove URLs
* Remove punctuation
* Remove special characters
* Remove numbers
* Remove unwanted symbols

### 3. Feature Extraction

Text data is converted into numerical vectors using:

* TF-IDF (Term Frequency – Inverse Document Frequency)

### 4. Model Training

The processed data is used to train:

* Logistic Regression Model
* Decision Tree Model

### 5. Prediction

Users can enter news content manually, and the system predicts whether the news is:

* Fake News
* Real News

---

## 🚀 Features

* Automatic text cleaning
* Balanced dataset training
* Real-time news prediction
* Multiple machine learning models
* Command-line interface
* Easy to understand and extend

---

## 📂 Project Structure

```text
Fake_News_Detection/
│
├── Dataset/
├── fake_news_detection.py
├── Project.pdf
└── README.md
```

---

## ▶️ How to Run

### Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

### Run the Program

```bash
python fake_news_detection.py
```

### Example

```text
Enter news text:

Government announces new education policy.

LR Prediction: Not A Fake News
DT Prediction: Not A Fake News
```

---

## 📈 Future Enhancements

* Graphical User Interface (Tkinter)
* Web Application using Flask
* Model Saving using Joblib
* Accuracy Visualization
* Prediction Confidence Score
* Live News Verification API

---

## 🎓 Academic Information

**Project Title:** Fake News Detection Using Machine Learning

**Project Type:** First-Year Engineering Mini Project

**Domain:** Machine Learning & Natural Language Processing

**Programming Language:** Python

---

## 👨‍💻 Author

**Mohammed Haji Mudabbir**

First-Year Engineering Student

GitHub: https://github.com/Mohammed-Haji-Mudabbir

---

## 📜 License

This project is intended for educational, learning, and academic purposes.
