import streamlit as st

from predict import predict


def keep_in_range(label, low, high):
    value = st.session_state[label]

    if value < low:
        st.session_state[label] = low
        st.toast(f"{label} can't be lower than {low}")
    elif value > high:
        st.session_state[label] = high
        st.toast(f"{label} can't be higher than {high}")


def measurement_input(label, low, high):
    if label not in st.session_state:
        st.session_state[label] = low

    return st.number_input(
        label,
        key=label,
        on_change=keep_in_range,
        args=(label, low, high),
    )


st.title("Iris Species Predictor change")
st.write("Enter the measurements to predict the iris species.")

sepal_length = measurement_input("Sepal length (cm)", 4.3, 7.9)
sepal_width = measurement_input("Sepal width (cm)", 2.0, 4.4)
petal_length = measurement_input("Petal length (cm)", 1.0, 6.9)
petal_width = measurement_input("Petal width (cm)", 0.1, 2.5)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: {species}")
