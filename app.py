import streamlit as st
from sklearn.model_selection import train_test_split

from core.data_loader import load_dataset
from core.target_detection import detect_target_column
from core.preprocessing import encode_target, scale_features
from core.model_factory import get_model
from core.evaluation import evaluate_model
from core.sample_datasets import load_iris_dataset
from utils.ui_helpers import load_css


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Train Your Own AI 🤖",
    layout="wide"
)

load_css("assets/styles.css")

st.title("🤖 Train Your Own AI")
st.write("Play, learn, and teach a machine like a game 🎮✨")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "df" not in st.session_state:
    st.session_state.df = None
if "model" not in st.session_state:
    st.session_state.model = None
if "trained" not in st.session_state:
    st.session_state.trained = False


# --------------------------------------------------
# STEP 1: Dataset Selection
# --------------------------------------------------
st.markdown("## 🧩 Step 1: Choose Your Data")
st.write("Upload your data 📂 or try our flower dataset 🌸")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "📂 Drag & drop your CSV file here",
        type=["csv"]
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🌸 Try Sample Flowers")
    st.write("Perfect for first-time explorers 👶")
    use_sample = st.button("🌸 Use Iris Flower Dataset")
    st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
if uploaded_file is not None:
    st.session_state.df = load_dataset(uploaded_file)
    st.session_state.trained = False
elif use_sample:
    st.session_state.df = load_iris_dataset()
    st.session_state.trained = False

if st.session_state.df is None:
    st.info("👆 Pick a dataset to start playing!")
    st.stop()

df = st.session_state.df


# --------------------------------------------------
# STEP 2: Dataset Preview
# --------------------------------------------------
st.markdown("## 👀 Step 2: Peek at the Data")

st.markdown('<div class="card">', unsafe_allow_html=True)
st.write(df.head())
st.write("📏 Size:", df.shape)
st.write("🧹 Missing values:")
st.write(df.isnull().sum())
st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------
# STEP 3: Target
# --------------------------------------------------
st.markdown("## 🎯 Step 3: What Should the AI Guess?")

st.markdown('<div class="card">', unsafe_allow_html=True)
target_col, _ = detect_target_column(df)

if target_col:
    st.success(f"🎯 Predicting: **{target_col}**")
else:
    target_col = st.selectbox("Pick the answer column", df.columns)
st.markdown('</div>', unsafe_allow_html=True)


X = df.drop(columns=[target_col])
y = encode_target(df[target_col])
num_classes = len(set(y))


# --------------------------------------------------
# STEP 4: Preprocessing
# --------------------------------------------------
st.markdown("## ⚙ Step 4: Prepare the Data")

st.markdown('<div class="card">', unsafe_allow_html=True)
scale_option = st.selectbox(
    "Number preparation",
    ["None", "Standardization", "Normalization"]
)
X = scale_features(X, scale_option)
st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------
# STEP 5: Split
# --------------------------------------------------
st.markdown("## 🔀 Step 5: Practice vs Test")

st.markdown('<div class="card">', unsafe_allow_html=True)
test_size = st.slider("Test size", 0.1, 0.5, 0.2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)
st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------
# STEP 6: Model
# --------------------------------------------------
st.markdown("## 🤖 Step 6: Choose a Brain")

st.markdown('<div class="card">', unsafe_allow_html=True)
model_name = st.selectbox(
    "Brain type",
    ["Logistic Regression", "Decision Tree"]
)
st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------
# STEP 7: Hyperparameters
# --------------------------------------------------
st.markdown("## 🎛 Step 7: Power Settings")

st.markdown('<div class="card">', unsafe_allow_html=True)
model_params = {}

if model_name == "Logistic Regression":
    model_params["C"] = st.slider("Learning Power", 0.01, 10.0, 1.0)
    model_params["solver"] = st.selectbox(
        "Thinking style",
        ["lbfgs", "liblinear", "saga"]
    )
    model_params["max_iter"] = st.slider("Thinking time", 100, 3000, 1000)
else:
    model_params["max_depth"] = st.slider("Tree height", 1, 30, 5)
    model_params["min_samples_split"] = st.slider("Leaf size", 2, 20, 2)
    model_params["criterion"] = st.selectbox(
        "Decision rule", ["gini", "entropy", "log_loss"]
    )

st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------
# STEP 8: Train
# --------------------------------------------------
st.markdown("## 🚀 Step 8: Train Your AI")

if st.button("🚀 Train My AI"):
    with st.spinner("🤖 AI is learning..."):
        model = get_model(model_name, model_params)
        model.fit(X_train, y_train)
        st.session_state.model = model
        st.session_state.trained = True

    st.balloons()
    st.success("🎉 Your AI is trained!")


# --------------------------------------------------
# RESULTS
# --------------------------------------------------
if st.session_state.trained:
    st.markdown("## 🏆 Results")
    evaluate_model(
        st.session_state.model,
        X_test,
        y_test
    )
