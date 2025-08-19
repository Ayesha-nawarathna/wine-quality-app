import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Load data & model
df = pd.read_csv("WineQT.csv")
model = pickle.load(open("model.pkl", "rb"))

st.title("🍷 Wine Quality Prediction App")
st.write("This app predicts whether a wine is **Good** or **Bad** based on its physicochemical properties.")

# Sidebar
st.sidebar.header("Navigation")
menu = st.sidebar.radio("Go to", ["Dataset Overview", "Visualizations", "Model Prediction", "Model Performance"])

# Dataset Overview
if menu == "Dataset Overview":
    st.subheader("Dataset Information")
    st.write(df.head())
    st.write("Shape:", df.shape)
    st.write("Columns:", df.columns.tolist())

# Visualizations
elif menu == "Visualizations":
    st.subheader("Exploratory Data Analysis")
    st.write("Wine Quality Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="quality", data=df, ax=ax)
    st.pyplot(fig)

    st.write("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(df.corr(), annot=False, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# Model Prediction
elif menu == "Model Prediction":
    st.subheader("Predict Wine Quality")
    # Input features
    fixed_acidity = st.number_input("Fixed Acidity", float(df['fixed acidity'].min()), float(df['fixed acidity'].max()))
    volatile_acidity = st.number_input("Volatile Acidity", float(df['volatile acidity'].min()), float(df['volatile acidity'].max()))
    citric_acid = st.number_input("Citric Acid", float(df['citric acid'].min()), float(df['citric acid'].max()))
    residual_sugar = st.number_input("Residual Sugar", float(df['residual sugar'].min()), float(df['residual sugar'].max()))
    chlorides = st.number_input("Chlorides", float(df['chlorides'].min()), float(df['chlorides'].max()))
    free_sulfur = st.number_input("Free Sulfur Dioxide", float(df['free sulfur dioxide'].min()), float(df['free sulfur dioxide'].max()))
    total_sulfur = st.number_input("Total Sulfur Dioxide", float(df['total sulfur dioxide'].min()), float(df['total sulfur dioxide'].max()))
    density = st.number_input("Density", float(df['density'].min()), float(df['density'].max()))
    pH = st.number_input("pH", float(df['pH'].min()), float(df['pH'].max()))
    sulphates = st.number_input("Sulphates", float(df['sulphates'].min()), float(df['sulphates'].max()))
    alcohol = st.number_input("Alcohol", float(df['alcohol'].min()), float(df['alcohol'].max()))

    features = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides, 
                          free_sulfur, total_sulfur, density, pH, sulphates, alcohol]])
    
    if st.button("Predict"):
        prediction = model.predict(features)
        result = "Good Quality 🍷" if prediction[0] == 1 else "Bad Quality 🍷"
        st.success(f"Prediction: {result}")

# Model Performance
elif menu == "Model Performance":
    st.subheader("Model Performance")
    st.write("Random Forest Accuracy: ~85% (example, depends on training)")
    st.write("Confusion Matrix and Metrics can be added from training notebook")
