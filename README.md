# 🍷 Wine Quality Prediction App

This project is part of the **Machine Learning Model Deployment with Streamlit** assignment.  
It predicts whether wine is of **Good Quality** or **Bad Quality** based on physicochemical features.

---

## 📊 Dataset
- Dataset: **Wine Quality Dataset (WineQT.csv)** from Kaggle.
- Features include acidity, sugar, chlorides, sulphates, alcohol, etc.
- Target variable:
  - **Good (quality ≥ 7)**
  - **Bad (quality ≤ 6)**

---

## 🛠️ Project Workflow
1. **Data Analysis & Preprocessing**
   - Handled missing values, duplicates
   - Created binary labels (Good/Bad)
   - Standardized features for model training
   - Visualized dataset (quality distribution, correlations, boxplots)

2. **Model Training (`Model_training.ipynb`)**
   - Trained Logistic Regression & Random Forest
   - Evaluated using accuracy, classification report, confusion matrix
   - Random Forest achieved best performance (~85%)
   - Saved trained model as `model.pkl`

3. **Streamlit App (`app.py`)**
   - **Dataset Overview:** preview data, shape, columns
   - **Visualizations:** quality distribution, heatmap, boxplots
   - **Model Prediction:** user inputs values → predicts wine quality
   - **Model Performance:** shows metrics & confusion matrix

4. **Deployment**
   - Repo hosted on GitHub
   - App deployed on **Streamlit Cloud**
   - Public URL: [Add your deployed app link here]

---

## 🚀 How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/wine-quality-app.git
   cd wine-quality-app
