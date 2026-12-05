# 🚗 Road Accident Risk Prediction System

A Machine Learning-based Road Accident Risk Prediction System developed using Python, Flask, and Scikit-learn. This project analyzes historical road accident data and predicts accident severity through an interactive web-based dashboard.

## 📌 Project Overview

Road accidents are one of the major concerns affecting public safety. Their severity depends on several factors, including road conditions, environmental conditions, vehicle-related factors, and other accident-related information.

This project uses Machine Learning classification algorithms to analyze accident data and predict the possible severity of road accidents.

The system provides a user-friendly web interface developed using Flask, HTML, CSS, and JavaScript, where users can enter accident-related information and receive prediction results.

## 🎯 Project Objectives

- Analyze historical road accident data.
- Perform data cleaning and preprocessing.
- Identify patterns and trends in accident data.
- Apply Machine Learning classification algorithms.
- Predict road accident severity.
- Develop an interactive web-based prediction dashboard.
- Display prediction results and class score distribution.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend Programming |
| Flask | Web Application Framework |
| Pandas | Data Manipulation |
| NumPy | Numerical Computing |
| Scikit-learn | Machine Learning |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| HTML | Frontend Structure |
| CSS | Frontend Styling |
| JavaScript | Frontend Interactivity |
| Joblib | Model Saving and Loading |

## 🤖 Machine Learning Algorithms

The following Machine Learning algorithms were implemented and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

### Model Evaluation Metrics

Models were evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Balanced Accuracy
- Confusion Matrix

## 📊 Dataset Information

The project uses historical road accident data for training and evaluation.

### Dataset Statistics

| Description | Records |
|---|---:|
| Original Dataset | 8,116 |
| Duplicate Records Identified | 4,063 |
| Cleaned Dataset | 4,053 |

### Target Variable: Accident Severity

The system predicts four accident severity categories:

1. Fatal
2. Grievous Injury
3. Minor Injury
4. No Injury

## 🔄 Project Workflow

The project follows these steps:

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Data Preprocessing
5. Feature Engineering
6. Train-Test Split
7. Machine Learning Model Training
8. Model Evaluation and Comparison
9. Model Selection
10. Flask Web Application Development
11. Accident Severity Prediction

## ✨ Key Features

- Interactive web-based dashboard.
- Accident information input form.
- Machine Learning-based accident severity prediction.
- Multiple classification algorithms.
- Data preprocessing and feature engineering.
- Prediction result visualization.
- Class score distribution.
- User-friendly interface.
- Flask-based backend integration.

## 🖥️ Application Screenshots

Add your actual project screenshots inside the `screenshots` folder.

### 1. Dashboard

![Dashboard](screenshots/dashboard.png)

### 2. Accident Information Form

![Accident Information Form](screenshots/accident-form.png)

### 3. Prediction Result

![Prediction Result](screenshots/prediction-result.png)

## 📂 Project Structure

```text
Road-Accident-Risk-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── decision_tree_pipeline.pkl
│   ├── random_forest_pipeline.pkl
│   └── logistic_regression_pipeline.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── screenshots/
│   ├── dashboard.png
│   ├── accident-form.png
│   └── prediction-result.png
│
└── reports/
```

*Note: This is an illustrative structure. Update it according to your actual project folders and filenames.*

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/ankuthapliyal/Road-Accident-Risk-Prediction.git
```

### 2. Navigate to Project Directory

```bash
cd Road-Accident-Risk-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask Application

```bash
python app.py
```

Open the local URL displayed in your terminal (usually http://127.0.0.1:5000/) in your web browser.

## 📈 Future Improvements

- Integration of real-time accident data.
- Improved prediction performance.
- Geographical accident hotspot visualization.
- Interactive accident risk maps.
- Deployment on a cloud platform.
- Integration of additional accident-related features.

## 👨‍💻 Developer

**Madan Mohan Thapliyal**

B.Tech – Computer Science and Engineering

THDC Institute of Hydropower Engineering & Technology

GitHub: [@ankuthapliyal](https://github.com/ankuthapliyal)

## ⭐ Support

If you find this project useful or interesting, consider giving this repository a star!

---

**Developed with Python, Flask, and Machine Learning.**
