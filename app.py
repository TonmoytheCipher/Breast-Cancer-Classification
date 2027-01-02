import pandas as pd
import streamlit as st
import numpy as np
from predict import predict

st.title("Breast Cancer Classification")
st.warning("Learning demo only , not for medical diagnosis !")

data = pd.read_csv("breast-cancer.csv")
sample = None
if st.button("Load Malignant sample"):
    sample = data.iloc[[0]]
if st.button("Load Benign sample"):
    sample = data.iloc[[19]]

if sample is not None:
    st.dataframe(sample.drop(columns=["id","diagnosis"]))
    p = float(predict(sample)[0])
    lebel = "Malignant" if p >= 0.5 else "Benign"

    st.subheader(f"Prediction : {lebel}")
    st.write(f"Probability of Malignant : {p:.1%}")


st.header("Upload your own csv file to test ")
file = st.file_uploader("CSV file with 30 feature columns", type="csv")

if file is not None:
    user_file = pd.read_csv(file)
    probs = predict(user_file)

    results = user_file.copy()
    results.insert(0, "Prediction", np.where(probs >= 0.5, "Malignant", "Benign"))
    results.insert(1, "Probability of malignant", probs.round(4))

    st.dataframe(results)