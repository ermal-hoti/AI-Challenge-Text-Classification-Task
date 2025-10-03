# AI Internship Challenge – Text Classification Task

## 📌 Overview
This project is developed as part of the **AI Internship Challenge – Text Classification Task**.  
The goal is to build a machine learning model that classifies text messages into categories such as **spam** or **ham (not spam)**.

##  Project Structure
```
ai-text-classification-challenge/
│── data/                 # Dataset files (CSV)
│── src/                  # Source code for preprocessing, training, evaluation, and prediction
│   ├── preprocess.py     # Data loading & preprocessing
│   ├── train.py          # Model training & saving
│   ├── evaluate.py       # Model evaluation
│   ├── predict.py        # Make predictions with trained model
│── README.md             # Project documentation
```

##  Requirements
- Python 3.8+
- Libraries: pandas, scikit-learn, joblib

Install dependencies with:
```bash
pip install pandas scikit-learn joblib
```

## Usage

### 1. Preprocess the data
```bash
python src/preprocess.py
```

### 2. Train the model
```bash
python src/train.py
```

### 3. Evaluate the model
```bash
python src/evaluate.py
```

### 4. Run predictions
```bash
python src/predict.py
```

When running predictions, you can input any text and the model will classify it as **spam** or **ham**.

Example:
```
> pershendetje, si je
🔮 Kategoria e parashikuar: ham

> do te jap nje milion euro
🔮 Kategoria e parashikuar: spam
```

## 📊 Model Performance
The model was trained using a **Naive Bayes classifier** and evaluated with accuracy, precision, recall, and F1-score.  
The performance may vary depending on dataset size and preprocessing.


