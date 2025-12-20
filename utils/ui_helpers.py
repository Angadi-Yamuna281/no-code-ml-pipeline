import streamlit as st

def load_css(path: str):
    with open(path) as f:
        css = f.read()

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )
