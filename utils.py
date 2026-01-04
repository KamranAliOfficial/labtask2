import streamlit as st
import requests
from streamlit_lottie import st_lottie

def load_lottieurl(url: str):
    """
    Loads a Lottie animation from a URL.
    """
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

def inject_custom_css():
    """
    Injects professional CSS for a Premium SaaS look.
    """
    st.markdown("""
        <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=Poppins:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        h1, h2, h3, h4, h5, h6 {
            font-family: 'Poppins', sans-serif;
            color: #1F2937; /* Gray 900 */
        }

        /* Gradient Background for Top Header */
        .main .block-container {
            padding-top: 2rem;
            max-width: 90rem;
        }

        /* Custom Button Styling */
        .stButton>button {
            background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
            color: white;
            border: none;
            border-radius: 12px;
            height: 50px;
            font-weight: 600;
            letter-spacing: 0.5px;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 15px -3px rgba(79, 70, 229, 0.4);
        }

        /* Input Fields */
        .stTextInput>div>div>input {
            border-radius: 8px;
            border: 1px solid #E5E7EB;
        }

        /* Card Styling for Metrics */
        .metric-card {
            background-color: white;
            border: 1px solid #E5E7EB;
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
            text-align: center;
            transition: all 0.3s ease;
        }
        .metric-card:hover {
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
            transform: translateY(-2px);
            border-color: #4F46E5;
        }
        .metric-value {
            font-family: 'Poppins', sans-serif;
            font-size: 2.5rem;
            font-weight: 700;
            background: -webkit-linear-gradient(#4F46E5, #7C3AED);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .metric-label {
            color: #6B7280;
            font-size: 0.875rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-top: 8px;
        }

        /* Tab Styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background-color: white;
            padding: 10px;
            border-radius: 12px;
            box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
        }
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            border-radius: 8px;
            font-weight: 600;
            color: #6B7280;
        }
        .stTabs [aria-selected="true"] {
            background-color: #EEF2FF;
            color: #4F46E5;
        }
        
        /* Expander Styling */
        .streamlit-expanderHeader {
            font-weight: 600;
            background-color: #F9FAFB;
            border-radius: 8px;
        }
        </style>
    """, unsafe_allow_html=True)

def render_header():
    """Renders the header section."""
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
            <h1 style='font-size: 3.5rem; margin-bottom: 0;'>AutoML <span style='color:#4F46E5'>Studio</span></h1>
            <p style='font-size: 1.2rem; color: #6B7280; margin-bottom: 2rem;'>
                Build, Train, and Deploy high-performance models in minutes.
            </p>
        """, unsafe_allow_html=True)
    return col2
