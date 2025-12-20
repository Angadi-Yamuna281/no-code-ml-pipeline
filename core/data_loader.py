import pandas as pd
import streamlit as st

def load_dataset(uploaded_file):
    df = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully!")
    return df
