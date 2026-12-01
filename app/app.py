import streamlit as st

from predict import predict


st.title("Iris Species Predictor")
st.write("Enter the measurements to predict the iris species.")

sepal_length = st.number_input("Sepal length (cm)")
sepal_width = st.number_input("Sepal width (cm)")
petal_length = st.number_input("Petal length (cm)")
petal_width = st.number_input("Petal width (cm)")

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: {species}")
