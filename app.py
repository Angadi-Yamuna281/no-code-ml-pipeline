import streamlit as st
from sklearn.model_selection import train_test_split

from core.data_loader import load_dataset
from core.target_detection import detect_target_column
from core.preprocessing import encode_target, scale_features
from core.model_factory import get_model
from core.evaluation import evaluate_model

from utils.ui_helpers import load_css

# Load CSS
load_css("assets/styles.css")

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="No-Code Machine Learning / No-Code Builder",
    layout="wide"
)

st.title("🛠 No-Code Machine Learning / No-Code Builder")


# --------------------------------------------------
# Upload Dataset
# --------------------------------------------------
uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file:

    # --------------------------------------------------
    # Load Dataset
    # --------------------------------------------------
    df = load_dataset(uploaded_file)

    # --------------------------------------------------
    # Dataset Summary
    # --------------------------------------------------
    st.subheader("📊 Dataset Summary")
    st.write(df.head())
    st.write("Shape:", df.shape)
    st.write("Missing Values:")
    st.write(df.isnull().sum())

    # --------------------------------------------------
    # Target Detection
    # --------------------------------------------------
    st.subheader("🎯 Target Column")

    target_col, candidates = detect_target_column(df)

    if target_col:
        st.success(f"Auto-detected target column: **{target_col}**")
        if len(candidates) > 1:
            st.info(f"Other possible targets: {candidates}")
    else:
        st.warning("Could not auto-detect target column")
        target_col = st.selectbox("Select target column manually", df.columns)

    # --------------------------------------------------
    # Feature / Target Split
    # --------------------------------------------------
    X = df.drop(columns=[target_col])
    y = encode_target(df[target_col])

    num_classes = len(set(y))

    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------
    st.subheader("⚙ Preprocessing")

    scale_option = st.selectbox(
        "Feature Scaling",
        ["None", "Standardization", "Normalization"]
    )

    X = scale_features(X, scale_option)

    # --------------------------------------------------
    # Train-Test Split
    # --------------------------------------------------
    st.subheader("🔀 Train-Test Split")

    test_size = st.slider(
        "Test Data Ratio",
        0.1, 0.5, 0.2, 0.05
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42
    )

    st.write(
        f"Training Samples: {X_train.shape[0]} | "
        f"Testing Samples: {X_test.shape[0]}"
    )

    # --------------------------------------------------
    # Model Selection
    # --------------------------------------------------
    st.subheader("🤖 Model Selection")

    model_name = st.selectbox(
        "Choose Model",
        ["Logistic Regression", "Decision Tree"]
    )

    # --------------------------------------------------
    # Model Hyperparameters
    # --------------------------------------------------
    st.subheader("🎛 Model Hyperparameters")

    model_params = {}

    # -------- Logistic Regression --------
    if model_name == "Logistic Regression":

        model_params["C"] = st.slider(
            "Regularization Strength (C)",
            0.01, 10.0, 1.0, 0.01
        )

        if num_classes > 2:
            st.info(
                f"Multiclass classification detected ({num_classes} classes). "
                "Using compatible solvers only."
            )
            solver_options = ["lbfgs", "saga"]   # ✅ multiclass-safe
        else:
            solver_options = ["lbfgs", "liblinear", "saga"]

        model_params["solver"] = st.selectbox(
            "Solver",
            solver_options
        )

        model_params["max_iter"] = st.slider(
            "Max Iterations",
            100, 3000, 1000, 100
        )

    # -------- Decision Tree --------
    elif model_name == "Decision Tree":

        model_params["max_depth"] = st.slider(
            "Max Depth",
            1, 30, 5
        )

        model_params["min_samples_split"] = st.slider(
            "Min Samples Split",
            2, 20, 2
        )

        model_params["criterion"] = st.selectbox(
            "Criterion",
            ["gini", "entropy", "log_loss"]
        )

    # --------------------------------------------------
    # Train Model
    # --------------------------------------------------
    st.subheader("🚀 Train Model")

    if st.button("Train Model"):
        model = get_model(model_name, model_params)
        model.fit(X_train, y_train)
        evaluate_model(model, X_test, y_test)
