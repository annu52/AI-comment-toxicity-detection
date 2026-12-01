
# Comment Toxicity Detection

## Project Overview

Comment Toxicity Detection is a Machine Learning and Deep Learning project that identifies toxic and harmful comments using Natural Language Processing (NLP).

The project uses a **Bidirectional Long Short-Term Memory (BiLSTM)** model to classify comments into six toxicity categories.

## Objectives

- Detect toxic comments automatically.
- Identify different types of harmful language.
- Predict toxicity for individual comments.
- Analyze multiple comments using CSV files.
- Provide an easy-to-use web application.

## Dataset

The project uses the Jigsaw Toxic Comment dataset.

- Training dataset: train.csv
- Testing dataset: test.csv

The training dataset contains six labels:

1. Toxic
2. Severe Toxic
3. Obscene
4. Threat
5. Insult
6. Identity Hate

Label format:
- 0 = Non-toxic
- 1 = Toxic

## Technologies Used

- Python
- Pandas
- NumPy
- Natural Language Processing (NLP)
- TensorFlow
- Keras
- BiLSTM
- Scikit-learn
- Streamlit
- Plotly
- Jupyter Notebook
- Visual Studio Code

## Project Structure

```text
Comment Toxicity/
│
├── artifacts/
│   ├── bilstm_model.keras
│   ├── tokenizer.json
│   └── config.json
│
├── preprocessing.ipynb
├── train_model.py
├── app.py
│
├── train.csv
├── test.csv
├── train_clean.csv
├── test_clean.csv
│
└── README.md
```

## Project Workflow

### 1. Data Preprocessing

- Load the training and testing datasets.
- Handle missing values.
- Clean comment text.
- Prepare cleaned datasets.
- Save the processed CSV files.

### 2. Model Training

- Convert text into numerical sequences.
- Apply padding to input sequences.
- Build a BiLSTM deep learning model.
- Train the model using six toxicity labels.

### 3. Model Evaluation

Evaluate the model using:

- Precision
- Recall
- F1-score
- ROC-AUC
- Classification Report

### 4. Web Application

Develop an interactive Streamlit application with:

- Dashboard
- Single Comment Prediction
- Batch CSV Prediction
- About Project

### 5. Prediction

The application predicts six toxicity categories and displays their probability scores.

Users can also upload CSV files and download prediction results.

## Installation

Install the required libraries:

```bash
pip install pandas numpy tensorflow scikit-learn streamlit plotly
```

## How to Run the Project

### Step 1: Open the project folder in VS Code.

### Step 2: Activate your Python environment.

### Step 3: Run the preprocessing notebook.

Open:

```text
preprocessing.ipynb
```

### Step 4: Train the model.

Run:

```bash
python train_model.py
```

### Step 5: Start the Streamlit application.

Run:

```bash
streamlit run app.py
```

### Step 6: Open the application.

```text
http://localhost:8501
```

## Application Features

- Individual comment toxicity detection.
- Six-category toxicity classification.
- Probability score visualization.
- Batch CSV comment analysis.
- Downloadable prediction reports.
- Interactive Streamlit dashboard.

## Conclusion

This project demonstrates how Natural Language Processing and Deep Learning can be used to detect harmful online comments.

The BiLSTM model analyzes text and predicts multiple toxicity categories. The Streamlit application provides an interactive interface for individual and batch comment analysis.

## Author

Developed as a Deep Learning and NLP project.

