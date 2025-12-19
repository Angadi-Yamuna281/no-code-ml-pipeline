import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(page_title="No-Code Machine Learning / No-Code Builder", layout="wide")
st.title("🛠 No-Code Machine Learning / No-Code Builder")

# -------------------------------
# Upload Dataset
# -------------------------------
uploaded_file = st.file_uploader("Upload your CSV dataset", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully!")

    # -------------------------------
    # Show Dataset Summary
    # -------------------------------
    st.subheader("Dataset Summary")
    st.write(df.head())
    st.write("Shape:", df.shape)
    st.write("Columns:", df.columns.tolist())
    st.write("Missing Values:\n", df.isnull().sum())

    # -------------------------------
    # Improved Auto Target Detection
    # -------------------------------
    def detect_target_column(df):
        """
        Automatically detect target column in the dataset.
        Heuristics:
        1. Prefer categorical or low-unique columns (less than 20 unique values)
        2. Avoid ID-like columns (containing 'id')
        3. If multiple candidates, pick the one with highest correlation to numeric features
        """
        # Candidate categorical / low-unique columns
        candidate_cols = [col for col in df.columns if df[col].nunique() < 20]
        candidate_cols = [col for col in candidate_cols if not col.lower().startswith('id')]

        # If only one candidate, return it
        if len(candidate_cols) == 1:
            return candidate_cols[0], candidate_cols

        # Multiple candidates – pick the one with most correlation with numeric features
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols and candidate_cols:
            corr_scores = {}
            for col in candidate_cols:
                corr_sum = df[numeric_cols].corrwith(pd.factorize(df[col])[0]).abs().sum()
                corr_scores[col] = corr_sum
            target_col = max(corr_scores, key=corr_scores.get)
            return target_col, candidate_cols

        # Fallback – no clear target
        return None, candidate_cols

    target_col, candidates = detect_target_column(df)

    if target_col:
        st.subheader("Auto-detected Target Column")
        st.write(f"Detected Target: **{target_col}**")
        if len(candidates) > 1:
            st.write("Other possible candidates:", candidates)
    else:
        st.warning("No clear target column detected. Please select manually.")
        target_col = st.selectbox("Select target column", df.columns)

    # -------------------------------
    # Preprocessing
    # -------------------------------
    st.subheader("Preprocessing Options")

    features = df.drop(columns=[target_col])
    target = df[target_col]

    # Encode categorical target if needed
    if target.dtype == 'object':
        le = LabelEncoder()
        target = le.fit_transform(target)

    scaling_option = st.selectbox("Select feature scaling", ["None", "Standardization", "Normalization"])

    if scaling_option != "None":
        numeric_features = features.select_dtypes(include=[np.number])
        if scaling_option == "Standardization":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
        features[numeric_features.columns] = scaler.fit_transform(numeric_features)
        st.write(f"{scaling_option} applied to numeric features.")

    # -------------------------------
    # Train-Test Split
    # -------------------------------
    st.subheader("Train-Test Split")
    test_size = st.slider("Select test data ratio", 0.1, 0.5, 0.2, 0.05)
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=test_size, random_state=42)
    st.write(f"Training set: {X_train.shape}, Testing set: {X_test.shape}")

    # -------------------------------
    # Model Selection
    # -------------------------------
    st.subheader("Model Selection")
    model_choice = st.selectbox("Choose Model", ["Logistic Regression", "Decision Tree"])

    if st.button("Train Model"):
        if model_choice == "Logistic Regression":
            model = LogisticRegression(max_iter=1000)
        else:
            model = DecisionTreeClassifier()

        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        st.success(f"Model trained! Accuracy: {acc:.2f}")

        # Confusion Matrix Visualization
        cm = confusion_matrix(y_test, y_pred)
        st.subheader("Confusion Matrix")
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        st.pyplot(plt)
