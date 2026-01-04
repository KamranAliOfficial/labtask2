import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
import logging
import time
from streamlit_lottie import st_lottie

# Import custom utils
from utils import inject_custom_css, load_lottieurl, render_header

# Machine Learning Libraries
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AutoML Studio Pro",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- INJECT PREMIUM CSS ---
inject_custom_css()

# --- LOGGING SETUP ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- LOAD ASSETS ---
lottie_data_analysis = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_qp1q7mct.json")
lottie_training = load_lottieurl("https://assets2.lottiefiles.com/packages/lf20_a2chheio.json")
lottie_success = load_lottieurl("https://assets10.lottiefiles.com/packages/lf20_xlkxtmul.json")

# --- SESSION STATE INITIALIZATION ---
if 'df' not in st.session_state:
    st.session_state.df = None
if 'df_clean' not in st.session_state:
    st.session_state.df_clean = None
if 'target_col' not in st.session_state:
    st.session_state.target_col = None
if 'problem_type' not in st.session_state:
    st.session_state.problem_type = "Classification"
if 'model_pipeline' not in st.session_state:
    st.session_state.model_pipeline = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None
if 'model_name' not in st.session_state:
    st.session_state.model_name = None

# --- CLASS: DATA PROCESSOR ---
class DataProcessor:
    def __init__(self, df):
        self.df = df

    def get_preprocessor(self):
        """Builds the sklearn preprocessing pipeline."""
        try:
            num_cols = self.df.select_dtypes(include=np.number).columns
            cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
            
            num_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])

            cat_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])

            preprocessor = ColumnTransformer([
                ('num', num_pipeline, num_cols),
                ('cat', cat_pipeline, cat_cols)
            ])
            return preprocessor
        except Exception as e:
            st.error(f"Error creating preprocessor: {str(e)}")
            return None

    def clean_basic(self):
        """Performs basic data cleaning."""
        df = self.df.copy()
        initial_rows = len(df)
        df.drop_duplicates(inplace=True)
        threshold = len(df) * 0.9
        df.dropna(axis=1, thresh=threshold, inplace=True)
        cleaned_rows = len(df)
        return df, initial_rows - cleaned_rows

# --- MAIN APPLICATION ---
def main():
    # Sidebar Profile
    with st.sidebar:
        st.image("https://ui-avatars.com/api/?name=Admin+User&background=4F46E5&color=fff", width=60)
        st.markdown("### Welcome, Admin")
        st.markdown("---")
        st.info("💡 **Tip:** Start by uploading a CSV in the first tab.")
    
    # Header Section
    header_col2 = render_header()
    with header_col2:
        if lottie_data_analysis:
            st_lottie(lottie_data_analysis, height=200, key="header_anim")

    # Tabs for workflow
    tab1, tab2, tab3 = st.tabs(["📂 Data Hub", "⚙️ Model Engine", "🚀 Performance"])

    # --- TAB 1: DATA ---
    with tab1:
        st.markdown("### Data Ingestion Layer")
        
        uploaded_file = st.file_uploader("", type=["csv"], help="Drag and drop your CSV file here")
        
        if uploaded_file:
            if st.session_state.df is None or (uploaded_file.name != getattr(st.session_state.get('uploaded_file_name'), 'name', '')):
                try:
                    df = pd.read_csv(uploaded_file)
                    st.session_state.df = df
                    st.session_state.df_clean = df
                    st.session_state.uploaded_file_name = uploaded_file
                    st.toast("Data Loaded Successfully!", icon="✅")
                except Exception as e:
                    st.error(f"Failed to load file: {str(e)}")

        if st.session_state.df is not None:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.dataframe(st.session_state.df.head(), use_container_width=True)
            
            with col2:
                st.write("**Quick Actions**")
                if st.button("✨ Smart Clean"):
                    with st.spinner("Analyzing and cleaning data..."):
                        processor = DataProcessor(st.session_state.df)
                        clean_df, dropped = processor.clean_basic()
                        st.session_state.df_clean = clean_df
                        time.sleep(0.8)
                        st.success(f"Optimized {dropped} rows")
            
            st.caption(f"Total Records: {st.session_state.df.shape[0]} | Features: {st.session_state.df.shape[1]}")

    # --- TAB 2: CONFIGURATION ---
    with tab2:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### Target Definiton")
            if st.session_state.df_clean is None:
                st.warning("⚠️ No data pipeline detected. Please upload data.")
            else:
                columns = st.session_state.df_clean.columns.tolist()
                target_index = len(columns) - 1 if columns else 0
                target = st.selectbox("Select Target Variable", columns, index=target_index)
                st.session_state.target_col = target
                
                # Auto-infer
                if target:
                    unique_vals = st.session_state.df_clean[target].nunique()
                    dtype = st.session_state.df_clean[target].dtype
                    inferred_type = "Classification"
                    if (dtype == 'float64' or dtype == 'float32') and unique_vals > 20:
                        inferred_type = "Regression"
                    
                    st.session_state.problem_type = st.radio("Problem Type", ["Classification", "Regression"], 
                                                           index=0 if inferred_type=="Classification" else 1)

        with col2:
            st.markdown("### Algorithm Selection")
            if st.session_state.problem_type == "Classification":
                models = ["RandomForest Classifier", "Logistic Regression", "Support Vector Machine"]
            else:
                models = ["RandomForest Regressor", "Linear Regression", "Support Vector Regressor"]
            
            selected_model_name = st.selectbox("Choose Model Architecture", models)
            st.session_state.model_name = selected_model_name

    # --- TAB 3: TRAINING ---
    with tab3:
        if st.session_state.df_clean is None or st.session_state.target_col is None:
             st.info("👈 Complete the setup in previous tabs to unlock training.")
        else:
            col_train, col_anim = st.columns([2, 1])
            
            with col_train:
                st.markdown("### Model Training")
                if st.button("Start Training Sequence", type="primary"):
                    with st.spinner("Allocating resources and training model..."):
                        try:
                            # Mimic complex process
                            progress_bar = st.progress(0)
                            for i in range(100):
                                time.sleep(0.01)
                                progress_bar.progress(i + 1)
                            
                            # Real Training Logic
                            X = st.session_state.df_clean.drop(columns=[st.session_state.target_col])
                            y = st.session_state.df_clean[st.session_state.target_col]
                            
                            processor = DataProcessor(X)
                            preprocessor = processor.get_preprocessor()
                            
                            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                            
                            name = st.session_state.model_name
                            if "RandomForest" in name:
                                model = RandomForestClassifier(n_estimators=100) if "Classifier" in name else RandomForestRegressor(n_estimators=100)
                            elif "Logistic" in name:
                                model = LogisticRegression(max_iter=1000)
                            elif "Linear" in name:
                                model = LinearRegression()
                            elif "Support Vector" in name:
                                model = SVC() if "Machine" in name else SVR()
                                
                            pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
                            pipeline.fit(X_train, y_train)
                            preds = pipeline.predict(X_test)
                            
                            st.session_state.model_pipeline = pipeline
                            
                            metrics = {}
                            if st.session_state.problem_type == "Classification":
                                metrics['Accuracy'] = accuracy_score(y_test, preds)
                            else:
                                metrics['R2 Score'] = r2_score(y_test, preds)
                                metrics['MSE'] = mean_squared_error(y_test, preds)
                                
                            st.session_state.metrics = metrics
                            st.toast("Training Complete!", icon="🎉")
                            
                        except Exception as e:
                            st.error(f"Training failed: {str(e)}")

            with col_anim:
                if lottie_training:
                    st_lottie(lottie_training, height=200, key="train_anim")

            # Display Results
            if st.session_state.metrics:
                st.markdown("---")
                cols = st.columns(len(st.session_state.metrics))
                for idx, (k, v) in enumerate(st.session_state.metrics.items()):
                    with cols[idx]:
                        val_str = f"{v:.2%}" if "Accuracy" in k else f"{v:.4f}"
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{val_str}</div>
                            <div class="metric-label">{k}</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("### Deployment Zone")
                buffer = io.BytesIO()
                joblib.dump(st.session_state.model_pipeline, buffer)
                buffer.seek(0)
                
                st.download_button(
                    label="📥 Download Production Model",
                    data=buffer,
                    file_name="production_model.pkl",
                    mime="application/octet-stream"
                )

if __name__ == "__main__":
    main()