import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

log_model = pickle.load(open("log_model.pkl", "rb"))
knn_model = pickle.load(open("knn_model.pkl", "rb"))
svm_model = pickle.load(open("svm_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Rain Prediction ML Project")

st.write("Enter Weather Details")

temperature = st.number_input("Temperature")
humidity = st.number_input("Humidity")
windspeed = st.number_input("Wind Speed")
pressure = st.number_input("Pressure")

if st.button("Predict"):

    input_data = np.array([[temperature, humidity, windspeed, pressure]])
    input_data = scaler.transform(input_data)

    log_pred = log_model.predict(input_data)
    knn_pred = knn_model.predict(input_data)
    svm_pred = svm_model.predict(input_data)

    st.subheader("Predictions")

    st.write("Logistic Regression:", "Rain" if log_pred[0] == 1 else "No Rain")
    st.write("KNN:", "Rain" if knn_pred[0] == 1 else "No Rain")
    st.write("SVM:", "Rain" if svm_pred[0] == 1 else "No Rain")

    # Accuracy Chart
    st.subheader("Model Accuracy Comparison")

    accuracies = [0.8, 0.75, 0.85]  # Example values (replace with real if needed)
    models = ["Logistic Regression", "KNN", "SVM"]

    plt.figure()
    plt.bar(models, accuracies, color = ["blue", "orange", "green"])
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Comparison")

    st.pyplot(plt)
