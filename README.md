# 🚗 Road Accident Risk Prediction System

A Machine Learning-based Road Accident Risk Prediction System developed using Python and Streamlit. This project analyzes road accident data and predicts accident severity using different Machine Learning algorithms.

## 📌 Project Overview

Road accidents are a major concern worldwide. This project aims to analyze historical road accident data and predict the severity of accidents using Machine Learning techniques.

The system provides an interactive web interface where users can enter accident-related information and get a predicted accident severity.

## 🎯 Objectives

- Analyze historical road accident data.
- Perform data cleaning and preprocessing.
- Explore accident patterns and trends.
- Apply Machine Learning classification algorithms.
- Predict accident severity.
- Display prediction results through an interactive dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Operations |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Web Application |
| Joblib | Model Saving and Loading |

## 🤖 Machine Learning Algorithms

The following algorithms were implemented and evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

Model performance was evaluated using classification metrics such as:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Balanced Accuracy

## 🔄 Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Feature Engineering
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Model Selection
10. Streamlit Web Application Development

## 📊 Dataset Information

- Original Dataset: 8,116 records
- Duplicate Records Identified: 4,063
- Cleaned Dataset: 4,053 records
- Target Variable: Accident Severity

The prediction task uses four accident severity categories:

1. Fatal
2. Grievous Injury
3. Minor Injury
4. No Injury

## ✨ Key Features

- Interactive accident information form.
- Machine Learning-based severity prediction.
- Multiple classification algorithms.
- Data preprocessing and cleaning.
- Prediction result visualization.
- Class score distribution dashboard.
- User-friendly Streamlit interface.

## 📂 Project Structure

```text
Road-Accident-Risk-Prediction/
│
├── app.py
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The structure above represents the main project components. Your actual folder structure may differ.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ankuthapliyal/Road-Accident-Risk-Prediction.git
```

### 2. Navigate to Project Folder

```bash
cd Road-Accident-Risk-Prediction
```

### 3. Create Virtual Environment (Optional)

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Future Improvements

- Integrate real-time accident data.
- Improve prediction performance.
- Add geographical accident risk visualization.
- Develop an interactive accident hotspot map.
- Deploy the application online.

## 👨‍💻 Developer

**Madan Mohan Thapliyal**

B.Tech – Computer Science and Engineering

THDC Institute of Hydropower Engineering & Technology

GitHub: [@ankuthapliyal](https://github.com/ankuthapliyal)

---

⭐ If you find this project interesting, consider giving it a star!
