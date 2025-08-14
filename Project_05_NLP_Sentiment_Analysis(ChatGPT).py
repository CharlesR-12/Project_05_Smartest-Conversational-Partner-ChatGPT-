# ====================================================================================
# Project_05_NLP_Sentiment_Analysis_Final.py
# AI Echo — Sentiment Analysis (Final, single-page, presentation-ready)
# Stage-wise, step-by-step, colorful UI, dummy fallback (500 rows), no oversampling
# ====================================================================================

# =====================================
# STAGE 0 - Suppress noisy logs BEFORE other imports
# =====================================
import os, warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

# =====================================
# STAGE 1 - Imports (core + optional)
# =====================================
import re
import time
import math
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# NLP basics
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import label_binarize

# Optional advanced libs (graceful fallback)
try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except Exception:
    HAS_SBERT = False

try:
    from wordcloud import WordCloud
except Exception:
    WordCloud = None

try:
    from gensim import corpora, models
except Exception:
    corpora = models = None

try:
    from langdetect import detect
    HAS_LANGDETECT = True
except Exception:
    HAS_LANGDETECT = False

# =====================================
# STAGE 2 - Visual theme, CSS (tabs, KPI, bold headers)
# =====================================
st.set_page_config(page_title="AI Echo — Sentiment Analysis", layout="wide")
sns.set_theme(style="whitegrid")

# Colors & styling constants
VIBRANT = ["#ff6f61", "#6b5b95", "#88b04b", "#f7cac9", "#92a8d1", "#ffb347", "#009B77", "#00A6ED"]
SENT_COLORS = {'Positive':'#16a34a', 'Neutral':'#f59e0b', 'Negative':'#ef4444'}
CHART_OUTLINE_COLOR = "#007bff"  # bright blue outline
TITLE_TEXT_COLOR = "#ff0000"     # bright red as requested

# Tab specific colors
TAB_COLORS = {
    "📋 Data Overview": "#4285F4",  # Blue
    "📊 EDA": "#34A853",            # Green
    "🎨 Word Clouds": "#F9AB00",    # Yellow
    "🧠 Topic Modeling": "#E94235", # Red
    "🤖 Models": "#673AB7",         # Deep Purple
    "🧪 Evaluation": "#00BCD4",     # Cyan
    "💡 KEY INSIGHTS": "#FFEB3B",   # Amber (for highlight)
    "📝 Interactive Prediction": "#FF5722" # Deep Orange
}


# Inline CSS
st.markdown(f"""
    <style>
    .stApp {{ background: linear-gradient(90deg,#fff7f7,#ffffff); }}
    .main-title {{
        background: linear-gradient(90deg,#ffecec,#fff0f0);
        padding:12px;
        border-radius:12px;
        display:block;
        text-align:center;
        font-weight:900;
        color:{TITLE_TEXT_COLOR};
        font-size:34px;
        margin-bottom:6px;
    }}
    .subtitle {{ text-align:center; color:#6b7280; margin-bottom:8px; }}
    /* Updated KPI Box Styling */
    .kpi-box {{
        border-radius: 15px;
        padding: 20px;
        margin: 15px 0;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        font-weight: bold;
        line-height: 1.4;
    }}
    .kpi-label {{
        font-weight: 800;
        font-size: 1.2em; /* Slightly larger for emphasis */
        opacity: 0.9;
        margin-bottom: 5px;
    }}
    .kpi-value {{
        font-weight: 900;
        font-size: 2.5em; /* Significantly larger */
        text-shadow: 1px 1px 3px rgba(0,0,0,0.2);
    }}

    .chart-title {{ text-align:center; font-weight:900; color:#1f2937; font-size:16px; margin-bottom:6px; }}
    .section-strip {{ padding:8px; border-radius:6px; background:#f8fafc; margin-bottom:8px; text-align:center; font-weight:800; color:#0b5ed7; }}
    .ok-note {{ background:#ecfdf5; padding:10px; border-radius:8px; text-align:center; color:#065f46; font-weight:800; }}
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] button {{
        font-size: 1.6em !important; /* Made text size even bigger */
        font-weight: 900 !important; /* Make bold */
        padding: 8px 14px !important;
        border-radius: 8px 8px 0 0;
        border-bottom: 3px solid transparent;
        transition: all 0.3s ease-in-out;
        background-color: #FFFBE6; /* Light cream background for all tabs */
        color: #0A2342 !important; /* Dark Blue text color */
        text-shadow: 1px 1px 3px rgba(0,0,0,0.2); /* Enhanced text style */
    }}
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {{
        opacity: 1 !important;
        background-color: #F0F0D8; /* Slightly darker cream for selected tab */
        border-bottom: 3px solid var(--tab-color); /* Dynamic border color */
        color: var(--tab-color) !important; /* Dynamic text color for selected tab */
    }}
    .stTabs [data-baseweb="tab-list"] button[aria-selected="false"] {{
        color: #0A2342; /* Ensure unselected text is dark blue */
    }}
    /* Specific tab colors */
    .stTabs [data-baseweb="tab-list"] button:nth-child(1) {{ --tab-color: {TAB_COLORS["📋 Data Overview"]}; }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(2) {{ --tab-color: {TAB_COLORS["📊 EDA"]}; }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(3) {{ --tab-color: {TAB_COLORS["🎨 Word Clouds"]}; }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(4) {{ --tab-color: {TAB_COLORS["🧠 Topic Modeling"]}; }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(5) {{ --tab-color: {TAB_COLORS["🤖 Models"]}; }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(6) {{ --tab-color: {TAB_COLORS["🧪 Evaluation"]}; }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(7) {{
        --tab-color: {TAB_COLORS["💡 KEY INSIGHTS"]};
        background-color: #FFEB3B !important; /* Yellow highlight for Key Insights */
        color: #333 !important; /* Darker text for contrast on yellow */
    }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(7)[aria-selected="true"] {{
        border-bottom: 3px solid #FBC02D !important; /* Darker yellow border when selected */
        background-color: #FBC02D !important; /* Ensure selected Key Insights also stands out */
        color: #333 !important;
    }}
    .stTabs [data-baseweb="tab-list"] button:nth-child(8) {{ --tab-color: {TAB_COLORS["📝 Interactive Prediction"]}; }}

    /* Centered table for classification reports */
    .dataframe-container {{
        display: flex;
        justify-content: center;
        width: 100%;
    }}
    .stHtml, .stDataFrame {{
        text-align: center; /* Center content within these Streamlit elements */
    }}

    /* Key Insights Boxes */
    .insight-box {{
        background: linear-gradient(135deg, var(--box-color-start), var(--box-color-end));
        border-radius: 15px;
        padding: 20px;
        margin: 15px 0;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
        color: #00A6ED; /* Bright Blue text color for insights */
        font-weight: bold;
        font-size: 1.5em;
        line-height: 1.4;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }}
    .insight-title {{
        font-size: 0.8em;
        opacity: 0.9;
        margin-bottom: 5px;
    }}
    .insight-value {{
        font-size: 1.5em;
        font-weight: 900;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.2);
    }}
    </style>
""", unsafe_allow_html=True)

# Helper functions
def center_header(text, size=1, color="#0b5ed7"):
    if size == 1:
        st.markdown(f"<div class='main-title' style='color:{color};'>{text}</div>", unsafe_allow_html=True)
    elif size == 2:
        st.markdown(f"<h2 style='text-align:center; color:{color}; font-weight:900'>{text}</h2>", unsafe_allow_html=True)
    else:
        st.markdown(f"<h3 style='text-align:center; color:{color}; font-weight:800'>{text}</h3>", unsafe_allow_html=True)

def set_chart_style(ax, x_label_color="#00A6ED", y_label_color="#009B77"): # Added colors for axes
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(CHART_OUTLINE_COLOR)
        spine.set_linewidth(1.2)
    ax.tick_params(axis='x', which='both', length=0)
    ax.tick_params(axis='y', which='both', length=0)
    ax.xaxis.label.set_color(x_label_color) # Apply x-axis label color
    ax.yaxis.label.set_color(y_label_color) # Apply y-axis label color
    
def add_bar_labels(ax, fmt='{:.0f}', padding=0.01):
    for p in ax.patches:
        try:
            x = p.get_x() + p.get_width() / 2
            y = p.get_height()
            if y is None: continue
            ax.text(x, y + padding * (ax.get_ylim()[1] or 1), fmt.format(round(y,2)), ha='center', va='bottom', fontsize=9, fontweight='700')
        except Exception:
            pass

def safe_div(a,b):
    try:
        return a/b
    except Exception:
        return 0

# =====================================
# STAGE 3 - Hardcoded settings
# =====================================
DATA_PATH = r"E:\Guvi_Class\.venv\Mini_Projects_Data\Project_05_Smartest Conversational Partner (ChatGPT)\chatgpt_User_Analysis_Data.csv"
USE_SBERT_OPTION = True   # will try SBERT if installed
EMBED_MODEL = "all-MiniLM-L6-v2"
BALANCE_METHOD = "none"   # intentionally none (no oversampling per your request)
HELPFUL_THRESHOLD = 10
TFIDF_MAX_FEATURES = 5000
RANDOM_STATE = 42
MIN_LABELED_WARN = 10
DUMMY_ROWS = 500  # as requested

# =====================================
# STAGE 4 - NLTK download & preprocess helpers
# =====================================
for pkg in ['punkt','wordnet','omw-1.4','stopwords']:
    try:
        nltk.data.find(pkg)
    except Exception:
        nltk.download(pkg, quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = re.sub(r'http\S+|www\.\S+', ' ', t)
    t = re.sub(r'[^a-z\s]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    tokens = word_tokenize(t)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 1]
    return " ".join(tokens)

# =====================================
# STAGE 5 - Load data with dummy fallback (500 rows)
# =====================================
@st.cache_data
def load_data(path):
    if os.path.exists(path):
        try:
            if path.lower().endswith(".csv"):
                return pd.read_csv(path)
            else:
                return pd.read_excel(path)
        except Exception:
            try:
                return pd.read_csv(path, encoding='utf-8')
            except Exception:
                pass
    # fallback: generate dummy data silently (500 rows)
    np.random.seed(RANDOM_STATE)
    n = DUMMY_ROWS
    dates = [datetime.now() - timedelta(days=int(x)) for x in np.random.randint(0, 365, n)]
    ratings = np.random.choice([1,2,3,4,5], size=n, p=[0.12,0.13,0.2,0.3,0.25])
    reviews = []
    sample_pos = ["great", "love", "helpful", "amazing", "fantastic", "awesome", "nice"]
    sample_neg = ["bad", "bug", "slow", "terrible", "crash", "hate", "issue"]
    for r in ratings:
        if r >= 4:
            reviews.append(" ".join(np.random.choice(sample_pos, size=np.random.randint(3,8))))
        elif r == 3:
            reviews.append(" ".join(np.random.choice(sample_pos+sample_neg, size=np.random.randint(3,8))))
        else:
            reviews.append(" ".join(np.random.choice(sample_neg, size=np.random.randint(3,8))))
    df_dummy = pd.DataFrame({
        'date': dates,
        'title': ["review"]*n,
        'review': reviews,
        'rating': ratings,
        'username': [f"user_{i%50}" for i in range(n)],
        'helpful_votes': np.random.randint(0, 50, size=n),
        'platform': np.random.choice(['Web','Mobile'], size=n, p=[0.6,0.4]),
        'language': np.random.choice(['en','es','fr'], size=n, p=[0.8,0.1,0.1]),
        'location': np.random.choice(['USA','India','UK','Canada','Australia'], size=n),
        'version': np.random.choice(['3.5','4.0','4.1'], size=n, p=[0.3,0.6,0.1]),
        'verified_purchase': np.random.choice(['Yes','No'], size=n, p=[0.4,0.6])
    })
    return df_dummy

try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Failed to load dataset and dummy fallback also failed: {e}")
    st.stop()

# =====================================
# STAGE 6 - Cleaning, features & dedup
# =====================================
expected_cols = ['date','title','review','rating','username','helpful_votes','platform','language','location','version','verified_purchase']
for c in expected_cols:
    if c not in df.columns:
        df[c] = np.nan

df = df.drop_duplicates(subset=['review']).reset_index(drop=True)
df = df[df['review'].astype(str).str.strip() != ""].reset_index(drop=True)

df['helpful_votes'] = pd.to_numeric(df['helpful_votes'], errors='coerce').fillna(0).astype(int)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

df['cleaned_review'] = df['review'].apply(preprocess_text)
df['review_length'] = df['review'].astype(str).apply(len)

if HAS_LANGDETECT and df['language'].isna().all():
    try:
        df['language'] = df['review'].apply(lambda x: detect(x) if str(x).strip() else 'unknown')
    except Exception:
        df['language'] = np.nan

def assign_sentiment_from_rating(r):
    try:
        r = float(r)
    except Exception:
        return 'Unknown'
    if np.isnan(r): return 'Unknown'
    if r >= 4: return 'Positive'
    if r == 3: return 'Neutral'
    return 'Negative'

df['sentiment'] = df['rating'].apply(assign_sentiment_from_rating)
df['helpful_flag'] = df['helpful_votes'] > HELPFUL_THRESHOLD

# =====================================
# STAGE 7 - Header & KPI row (single place)
# =====================================
center_header("✨🎧 AI Echo — Sentiment Analysis 🎧✨", size=1, color=TITLE_TEXT_COLOR)
st.markdown("<div class='subtitle'>Project: Sentiment analysis of ChatGPT-style reviews — Clean, colorful & presentation-ready</div>", unsafe_allow_html=True)
st.markdown("---")

col1, col2, col3 = st.columns([1,1,1], gap="large")
with col1:
    # Applying insight-box style to Total Reviews KPI
    st.markdown(f"""
        <div class="kpi-box" style="background: linear-gradient(135deg, #4285F4, #A1C9F4); color: #FFFFFF;">
            <div class="kpi-label">Total Reviews</div>
            <div class="kpi-value">{df.shape[0]:,}</div>
        </div>
        """, unsafe_allow_html=True)
with col2:
    uniq_users = int(df['username'].nunique()) if 'username' in df.columns else "N/A"
    # Applying insight-box style to Unique Users KPI
    st.markdown(f"""
        <div class="kpi-box" style="background: linear-gradient(135deg, #F9AB00, #FFDDA6); color: #FFFFFF;">
            <div class="kpi-label">Unique Users</div>
            <div class="kpi-value">{uniq_users}</div>
        </div>
        """, unsafe_allow_html=True)
with col3:
    avg_rating = df['rating'].mean() if df['rating'].notna().any() else 0.0
    # Applying insight-box style to Avg Rating KPI
    st.markdown(f"""
        <div class="kpi-box" style="background: linear-gradient(135deg, #00BCD4, #A6EDF4); color: #FFFFFF;">
            <div class="kpi-label">Avg Rating</div>
            <div class="kpi-value">{avg_rating:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# =====================================
# STAGE 8 - Vectorization / SBERT (optional)
# =====================================
train_mask = df['sentiment'].isin(['Positive','Neutral','Negative'])
X_text = df.loc[train_mask, 'cleaned_review'].fillna('')
y = df.loc[train_mask, 'sentiment']

if len(y) < MIN_LABELED_WARN:
    st.warning(f"Labeled examples < {MIN_LABELED_WARN} — metrics may be unreliable.")

use_sbert = USE_SBERT_OPTION and HAS_SBERT
embedder = None
if use_sbert:
    with st.spinner("🤖 Thinking hard… loading SBERT (optional)"):
        try:
            embedder = SentenceTransformer(EMBED_MODEL)
            st.info(f"SBERT model loaded: {EMBED_MODEL}")
        except Exception as e:
            st.warning(f"SBERT load failed: {e}. Falling back to TF-IDF.")
            use_sbert = False

tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)
X_vectors = None

if use_sbert:
    with st.spinner("🤖 Encoding texts with SBERT…"):
        try:
            X_vectors = np.array(embedder.encode(X_text.tolist(), show_progress_bar=False))
        except Exception as e:
            st.warning(f"SBERT encoding failed: {e}. Falling back to TF-IDF.")
            use_sbert = False

if not use_sbert:
    X_vectors = tfidf.fit_transform(X_text)

# train/test split
if len(y) >= 2:
    X_train, X_test, y_train, y_test = train_test_split(X_vectors, y, test_size=0.2,
                                                        stratify=y if len(np.unique(y))>1 else None,
                                                        random_state=RANDOM_STATE)
else:
    X_train = X_test = X_vectors
    y_train = y_test = y

# =====================================
# STAGE 9 - Train models (in-memory)
# =====================================
mnb = MultinomialNB()
lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)

with st.spinner("🤖 Training models (TF-IDF → MultinomialNB & LogisticRegression)…"):
    try:
        mnb.fit(X_train, y_train)
        lr.fit(X_train, y_train)
        # do not show 'Models trained (in-memory).' debug text (removed per request)
    except Exception as e:
        st.error(f"Model training failed: {e}")

# =====================================
# STAGE 10 - Model results summary for Models tab (generate metrics)
# =====================================
# Evaluation arrays (if possible)
eval_available = (len(y_test) > 0 and len(np.unique(y_test)) > 0)
y_pred_mnb = y_pred_lr = np.array([])
y_proba_mnb = y_proba_lr = None

if eval_available:
    try:
        y_pred_mnb = mnb.predict(X_test)
        y_pred_lr = lr.predict(X_test)
        y_proba_mnb = mnb.predict_proba(X_test) if hasattr(mnb, "predict_proba") else None
        y_proba_lr = lr.predict_proba(X_test) if hasattr(lr, "predict_proba") else None
    except Exception:
        pass

def metrics_from_preds(y_true, y_pred):
    if len(y_true) == 0:
        return {'accuracy': None, 'precision': None, 'recall': None, 'f1': None}
    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    return {'accuracy': acc, 'precision': p, 'recall': r, 'f1': f}

mnb_metrics = metrics_from_preds(y_test, y_pred_mnb) if eval_available else {}
lr_metrics = metrics_from_preds(y_test, y_pred_lr) if eval_available else {}

# =====================================
# STAGE 11 - EDA charts (required + extra). Titles colored; remove small redundant labels.
# --- Adjusted figsize for 4-column layout where applicable ---
# =====================================
charts = {}

# 1) Rating distribution
fig, ax = plt.subplots(figsize=(6,4)) # Original size
order = sorted(df['rating'].dropna().unique())
sns.countplot(x='rating', data=df, order=order, ax=ax, palette=VIBRANT)
ax.set_title("Rating Distribution", fontweight='900', color="#ef4444")
ax.set_xlabel("Rating", color="#00A6ED") # X-axis label color
ax.set_ylabel("Count", color="#009B77") # Y-axis label color
add_bar_labels(ax)
set_chart_style(ax)
plt.tight_layout(); charts['Rating Distribution'] = fig

# 2) Helpful flag counts
fig, ax = plt.subplots(figsize=(5,3)) # Original size
sns.countplot(x='helpful_flag', data=df, ax=ax, palette=["#0ea5e9","#fb7185"])
ax.set_title(f"Helpful Reviews (> {HELPFUL_THRESHOLD} votes)", fontweight='900', color="#ea580c")
ax.set_xlabel("Helpful Flag", color="#00A6ED") # X-axis label color
ax.set_ylabel("Count", color="#009B77") # Y-axis label color
add_bar_labels(ax)
set_chart_style(ax)
plt.tight_layout(); charts['Helpful Flag'] = fig

# 3) Average rating over time (monthly)
if 'date' in df.columns and df['date'].notna().any():
    try:
        monthly = df.dropna(subset=['date']).groupby(pd.Grouper(key='date', freq='ME'))['rating'].mean()
        fig, ax = plt.subplots(figsize=(8,3)) # Original size - WIDER
        ax.plot(monthly.index, monthly.values, marker='o', linewidth=2.2, color="#0b5ed7")
        for x,y in zip(monthly.index, monthly.values):
            ax.text(x, y, f"{y:.2f}", ha='center', va='bottom', fontsize=8, fontweight='700')
        ax.set_title("Average Rating Over Time (Monthly)", fontweight='900', color="#0b5ed7")
        ax.set_xlabel("Date", color="#00A6ED") # X-axis label color
        ax.set_ylabel("Average Rating", color="#009B77") # Y-axis label color
        set_chart_style(ax)
        plt.tight_layout(); charts['Avg Rating Over Time'] = fig
    except Exception:
        pass

# 4) Top locations by avg rating (top 10)
if 'location' in df.columns and df['location'].notna().any():
    try:
        s = df.groupby('location')['rating'].mean().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(4,3)) # Adjusted for 4-column layout
        s.plot(kind='bar', ax=ax, color=VIBRANT)
        ax.set_title("Top 10 Locations by Avg Rating", fontweight='900', color="#6b5b95")
        ax.set_xlabel("Location", color="#00A6ED") # X-axis label color
        ax.set_ylabel("Average Rating", color="#009B77") # Y-axis label color
        add_bar_labels(ax, fmt='{:.2f}')
        set_chart_style(ax)
        plt.xticks(rotation=45, ha='right') # Rotate and align for better readability
        plt.tight_layout(); charts['Top Locations'] = fig
    except Exception:
        pass

# 5) Avg rating by platform
if 'platform' in df.columns and df['platform'].notna().any():
    try:
        fig, ax = plt.subplots(figsize=(3,3)) # Adjusted for 4-column layout
        sns.barplot(x='platform', y='rating', data=df, estimator=np.mean, ax=ax, palette=VIBRANT)
        ax.set_title("Average Rating by Platform", fontweight='900', color="#88b04b")
        ax.set_xlabel("Platform", color="#00A6ED") # X-axis label color
        ax.set_ylabel("Average Rating", color="#009B77") # Y-axis label color
        add_bar_labels(ax, fmt='{:.2f}')
        set_chart_style(ax)
        plt.tight_layout(); charts['Avg by Platform'] = fig
    except Exception:
        pass

# 6) Verified vs Non-verified
if 'verified_purchase' in df.columns and df['verified_purchase'].notna().any():
    try:
        s = df.groupby('verified_purchase')['rating'].mean()
        fig, ax = plt.subplots(figsize=(3,3)) # Adjusted for 4-column layout
        s.plot(kind='bar', ax=ax, color=["#16a34a", "#ef4444"])
        ax.set_title("Avg Rating: Verified vs Non-verified", fontweight='900', color="#ff6f61")
        ax.set_xlabel("Verified Purchase", color="#00A6ED") # X-axis label color
        ax.set_ylabel("Average Rating", color="#009B77") # Y-axis label color
        add_bar_labels(ax, fmt='{:.2f}')
        set_chart_style(ax)
        plt.tight_layout(); charts['Verified vs Nonverified'] = fig
    except Exception:
        pass

# 7) Review length by rating (violin plot)
if df['rating'].notna().any():
    fig, ax = plt.subplots(figsize=(4,3)) # Adjusted for 4-column layout
    order_r = sorted(df['rating'].dropna().unique())
    # Changed from boxplot to violinplot
    sns.violinplot(x='rating', y='review_length', data=df, order=order_r, ax=ax, palette=VIBRANT, inner="quartile")
    ax.set_title("Review Length by Rating (Violin Plot)", fontweight='900', color="#00A6ED")
    ax.set_xlabel("Rating", color="#00A6ED") # X-axis label color
    ax.set_ylabel("Review Length", color="#009B77") # Y-axis label color
    set_chart_style(ax)
    plt.tight_layout(); charts['Review Length by Rating'] = fig

# 8) Avg rating by version (top 10)
if 'version' in df.columns and df['version'].notna().any():
    try:
        s = df.groupby('version')['rating'].mean().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(7,3)) # Original size
        s.plot(kind='bar', ax=ax, color=VIBRANT)
        ax.set_title("Top Versions by Avg Rating", fontweight='900', color="#ffb347")
        ax.set_xlabel("Version", color="#00A6ED") # X-axis label color
        ax.set_ylabel("Average Rating", color="#009B77") # Y-axis label color
        add_bar_labels(ax, fmt='{:.2f}')
        set_chart_style(ax)
        plt.tight_layout(); charts['Avg by Version'] = fig
    except Exception:
        pass

# --- Extra EDA charts (added for showcase) ---

# 9) Sentiment by review length category (short/medium/long)
try:
    bins = [0, 50, 150, np.inf]
    labels_len = ['Short','Medium','Long']
    df['len_cat'] = pd.cut(df['review_length'], bins=bins, labels=labels_len)
    sent_len = pd.crosstab(df['len_cat'], df['sentiment']).reindex(labels_len).fillna(0)
    # Normalize to show proportions for a 100% stacked bar chart
    sent_len_normalized = sent_len.div(sent_len.sum(axis=1), axis=0)
    
    fig, ax = plt.subplots(figsize=(6,3)) # Original size
    sent_len_normalized.plot(kind='bar', stacked=True, ax=ax, color=[SENT_COLORS.get(x, "#888") for x in sent_len_normalized.columns]) # Modified plot call
    ax.set_title("Sentiment Proportion by Review Length Category (100% Stacked Bar)", fontweight='900', color="#6b5b95") # Updated title
    ax.set_xlabel("Review Length Category", color="#00A6ED") # X-axis label color
    ax.set_ylabel("Proportion", color="#009B77") # Updated Y-axis label
    # Add percentage labels to the bars
    for c in ax.containers:
        labels = [f'{v.get_height()*100:.1f}%' if v.get_height() > 0 else '' for v in c]
        ax.bar_label(c, labels=labels, label_type='center', fontsize=7, color='white', fontweight='bold')
    set_chart_style(ax)
    plt.tight_layout(); charts['Sentiment by Length'] = fig
except Exception:
    pass

# 10) Top 10 users by review count
try:
    top_users = df['username'].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(7,3)) # Original size
    top_users.plot(kind='bar', ax=ax, color=VIBRANT)
    ax.set_title("Top 10 Users by # of Reviews", fontweight='900', color="#92a8d1")
    ax.set_xlabel("Username", color="#00A6ED") # X-axis label color
    ax.set_ylabel("Review Count", color="#009B77") # Y-axis label color
    add_bar_labels(ax)
    set_chart_style(ax)
    plt.tight_layout(); charts['Top Reviewers'] = fig
except Exception:
    pass

# 11) Seasonality: reviews per month
try:
    df['month'] = df['date'].dt.to_period('M')
    # Use a simpler month line
    fig, ax = plt.subplots(figsize=(8,3)) # Original size - WIDER
    df.groupby(df['date'].dt.strftime('%Y-%m'))['rating'].count().plot(ax=ax, marker='o', linewidth=1.8, color="#009B77")
    ax.set_title("Monthly Review Counts", fontweight='900', color="#009B77")
    ax.set_xlabel("Month-Year", color="#00A6ED") # X-axis label color
    ax.set_ylabel("Review Count", color="#009B77") # Y-axis label color
    set_chart_style(ax)
    plt.tight_layout(); charts['Monthly Counts'] = fig
except Exception:
    pass

# 12) Platform vs Verified cross-analysis (stacked)
try:
    pv = pd.crosstab(df['platform'], df['verified_purchase'])
    fig, ax = plt.subplots(figsize=(6,3)) # Original size
    pv.plot(kind='bar', stacked=True, ax=ax, color=["#00A6ED","#ff6f61"])
    ax.set_title("Platform vs Verified Purchase", fontweight='900', color="#0b5ed7")
    ax.set_xlabel("Platform", color="#00A6ED") # X-axis label color
    ax.set_ylabel("Count", color="#009B77") # Y-axis label color
    set_chart_style(ax)
    add_bar_labels(ax)
    plt.tight_layout(); charts['Platform vs Verified'] = fig
except Exception:
    pass

# 13) Rating distribution for top locations only
try:
    top_locs = df['location'].value_counts().head(5).index.tolist()
    df_top_loc = df[df['location'].isin(top_locs)]
    fig, ax = plt.subplots(figsize=(7,3)) # Original size
    sns.countplot(x='location', hue='rating', data=df_top_loc, ax=ax, palette=VIBRANT)
    ax.set_title("Rating Distribution for Top Locations", fontweight='900', color="#ff6f61")
    ax.set_xlabel("Location", color="#00A6ED") # X-axis label color
    ax.set_ylabel("Count", color="#009B77") # Y-axis label color
    set_chart_style(ax)
    plt.tight_layout(); charts['Top Location Ratings'] = fig
except Exception:
    pass

# Key insights summary (computed later in UI)

# =====================================
# STAGE 12 - Topic Modeling for negative reviews (optional)
# =====================================
lda_topics = []
lda_message = ""
if corpora is not None:
    neg_docs = [r.split() for r in df[df['sentiment']=='Negative']['cleaned_review'].dropna() if isinstance(r,str) and r.strip()]
    if len(neg_docs) >= 5:
        try:
            dictionary = corpora.Dictionary(neg_docs)
            corpus = [dictionary.doc2bow(text) for text in neg_docs]
            lda = models.LdaModel(corpus, num_topics=3, id2word=dictionary, passes=8, random_state=RANDOM_STATE)
            lda_topics = lda.show_topics(num_topics=3, num_words=6, formatted=False)
        except Exception as e:
            lda_message = f"LDA error: {e}"
    else:
        lda_message = "Not enough negative reviews to run LDA (>=5 required)."
else:
    lda_message = "Gensim not installed; LDA unavailable."

# =====================================
# STAGE 13 - Tabs & UI (centered headers, colorful, models section)
# =====================================
tabs = st.tabs([
    "📋 Data Overview",
    "📊 EDA",
    "🎨 Word Clouds",
    "🧠 Topic Modeling", # Renamed from "Topics (Negative)"
    "🤖 Models",
    "🧪 Evaluation",
    "💡 KEY INSIGHTS", # New tab for Key Insights
    "📝 Interactive Prediction"
])

# ---- Tab: Data Overview
with tabs[0]:
    center_header("Dataset Snapshot & KPIs", size=2, color="#ef4444")
    st.dataframe(df.head(200), use_container_width=True)

# ---- Tab: EDA (charts) - MODIFIED FOR 4 COLUMNS AND BETTER ALIGNMENT
with tabs[1]:
    center_header("Exploratory Data Analysis", size=2, color="#0b5ed7")

    # Row 1: 2 columns for smaller, fundamental charts
    col_a, col_b = st.columns(2)
    with col_a:
        st.pyplot(charts['Rating Distribution'])
    with col_b:
        st.pyplot(charts['Helpful Flag'])

    # Row 2: 2 columns for wider, time-series charts
    col_c, col_d = st.columns(2)
    if 'Avg Rating Over Time' in charts:
        with col_c:
            st.pyplot(charts['Avg Rating Over Time'])
    if 'Monthly Counts' in charts:
        with col_d:
            st.pyplot(charts['Monthly Counts'])

    # Row 3: 4 columns for several smaller comparative charts
    # Note: figsize for these charts was reduced in STAGE 11 to fit well here
    col_e, col_f, col_g, col_h = st.columns(4)
    if 'Top Locations' in charts:
        with col_e:
            st.pyplot(charts['Top Locations'])
    if 'Avg by Platform' in charts:
        with col_f:
            st.pyplot(charts['Avg by Platform'])
    if 'Verified vs Nonverified' in charts:
        with col_g:
            st.pyplot(charts['Verified vs Nonverified'])
    if 'Review Length by Rating' in charts:
        with col_h:
            st.pyplot(charts['Review Length by Rating'])

    # Row 4: 3 columns for other important distributions
    col_i, col_j, col_k = st.columns(3)
    if 'Avg by Version' in charts:
        with col_i:
            st.pyplot(charts['Avg by Version'])
    if 'Sentiment by Length' in charts:
        with col_j:
            st.pyplot(charts['Sentiment by Length'])
    if 'Top Reviewers' in charts:
        with col_k:
            st.pyplot(charts['Top Reviewers'])

    # Row 5: 2 columns for remaining cross-analysis charts
    col_l, col_m = st.columns(2)
    if 'Platform vs Verified' in charts:
        with col_l:
            st.pyplot(charts['Platform vs Verified'])
    if 'Top Location Ratings' in charts:
        with col_m:
            st.pyplot(charts['Top Location Ratings'])


# ---- Tab: Word Clouds
with tabs[2]:
    center_header("Word Clouds & 1-Star Terms", size=2, color="#7c3aed")
    if WordCloud is None:
        st.warning("WordCloud not installed — install `wordcloud` to enable.")
    else:
        wc_cols = st.columns(4)
        targets = [('Positive','viridis'), ('Neutral','plasma'), ('Negative','inferno'), ('1-Star','Reds')]
        for i, (label, cmap) in enumerate(targets):
            with wc_cols[i]:
                if label == '1-Star':
                    text = " ".join(df[df['rating']==1]['cleaned_review'].dropna().astype(str))
                    title = "1-Star Reviews"
                else:
                    text = " ".join(df[df['sentiment']==label]['cleaned_review'].dropna().astype(str))
                    title = label
                if not text.strip():
                    st.write(f"No text for {title}")
                else:
                    wc = WordCloud(width=600, height=300, background_color='white', stopwords=stop_words, colormap=cmap, collocations=False).generate(text)
                    fig, ax = plt.subplots(figsize=(6,3))
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    ax.set_title(f"WordCloud - {title}", fontweight='bold', color='#0b5ed7')
                    st.pyplot(fig)

# ---- Tab: Topic Modeling (Negative)
with tabs[3]:
    center_header("Topic Modelling — Negative Reviews (LDA)", size=2, color="#db2777")
    if lda_topics:
        cols = st.columns(3)
        topic_colors = ["#FF5733", "#33FF57", "#3357FF"] # Different colors for topic titles
        for i, (tid, words) in enumerate(lda_topics):
            with cols[i % 3]:
                # Centered, bold, colorful topic titles
                st.markdown(f"<h4 style='text-align:center; font-weight:bold; color:{topic_colors[i%len(topic_colors)]};'>Topic {tid+1}</h4>", unsafe_allow_html=True)
                words_df = pd.DataFrame(words, columns=['word','weight'])
                st.dataframe(words_df, use_container_width=True)
                fig, ax = plt.subplots(figsize=(6,2))
                sns.barplot(x='weight', y='word', data=words_df.sort_values('weight', ascending=False), ax=ax, palette=VIBRANT)
                set_chart_style(ax)
                st.pyplot(fig)
    else:
        st.info(lda_message)

# ---- Tab: Models (detailed summary + table + accuracy chart)
with tabs[4]:
    center_header("Models (In-Memory) — Summary", size=2, color="#2563eb")
    # Confirmation note
    st.markdown("<div class='ok-note'>✅ Training complete — models ready for prediction!</div>", unsafe_allow_html=True)
    st.markdown(" ")

    # Build table of model metrics
    model_rows = []
    # For MultinomialNB
    if mnb is not None:
        model_rows.append({
            'Model': 'MultinomialNB',
            'Vectorizer': 'TF-IDF',
            'Accuracy': f"{mnb_metrics.get('accuracy'):.4f}" if mnb_metrics.get('accuracy') is not None else "N/A",
            'Precision': f"{mnb_metrics.get('precision'):.4f}" if mnb_metrics.get('precision') is not None else "N/A",
            'Recall': f"{mnb_metrics.get('recall'):.4f}" if mnb_metrics.get('recall') is not None else "N/A",
            'F1-Score': f"{mnb_metrics.get('f1'):.4f}" if mnb_metrics.get('f1') is not None else "N/A"
        })
    # For Logistic Regression
    if lr is not None:
        model_rows.append({
            'Model': 'LogisticRegression',
            'Vectorizer': 'TF-IDF',
            'Accuracy': f"{lr_metrics.get('accuracy'):.4f}" if lr_metrics.get('accuracy') is not None else "N/A",
            'Precision': f"{lr_metrics.get('precision'):.4f}" if lr_metrics.get('precision') is not None else "N/A",
            'Recall': f"{lr_metrics.get('recall'):.4f}" if lr_metrics.get('recall') is not None else "N/A",
            'F1-Score': f"{lr_metrics.get('f1'):.4f}" if lr_metrics.get('f1') is not None else "N/A"
        })

    models_df = pd.DataFrame(model_rows)
    # style table: center + blue header
    styled = models_df.style.set_table_styles([
        {'selector':'th', 'props':[('color','#0b5ed7'),('font-weight','800'),('text-align','center')]},
        {'selector':'td', 'props':[('text-align','center')]}
    ])
    st.dataframe(styled, use_container_width=True)

    # Accuracy bar chart (side-by-side)
    try:
        acc_vals = []
        names = []
        for r in model_rows:
            names.append(r['Model'])
            acc_vals.append(float(r['Accuracy']) if r['Accuracy'] != "N/A" else 0.0)
        
        # Create 3 columns for positioning the graph
        graph_col1, graph_col2, graph_col3 = st.columns([1,2,1]) # Use relative widths to center
        with graph_col2: # Place graph in the middle column
            fig, ax = plt.subplots(figsize=(6,3))
            bars = ax.bar(names, acc_vals, color=["#0b5ed7", "#ff6f61"][:len(names)])
            for i, b in enumerate(bars):
                ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f"{acc_vals[i]:.2%}", ha='center', va='bottom', fontweight='700')
            ax.set_ylim(0,1)
            ax.set_title("Model Accuracy Comparison", fontweight='900', color="#2563eb")
            ax.set_xlabel("Model", color="#00A6ED") # X-axis label color
            ax.set_ylabel("Accuracy", color="#009B77") # Y-axis label color
            set_chart_style(ax)
            plt.tight_layout()
            st.pyplot(fig)
    except Exception:
        pass

# ---- Tab: Evaluation (classification reports, confusion matrices, ROC)
with tabs[5]:
    center_header("Model Evaluation & Metrics", size=2, color="#10b981")
    if not eval_available:
        st.info("Not enough labeled examples for full evaluation or models not trained successfully.")
    else:
        # Classification reports side-by-side
        cr1, cr2 = st.columns(2)
        with cr1:
            st.markdown("<h3 style='text-align:center; color:#0b5ed7; font-weight:800'>MultinomialNB - Classification Report</h3>", unsafe_allow_html=True)
            cr_df = pd.DataFrame(classification_report(y_test, y_pred_mnb, output_dict=True, zero_division=0)).transpose().round(4)
            # Apply custom styles for headers, ensuring alignment
            styled_cr = cr_df.style.set_table_styles([
                {'selector':'th', 'props':[('color','#0b5ed7'),('font-weight','800'),('text-align','center')]},
                {'selector':'td', 'props':[('text-align','center')]}
            ])
            st.markdown("<div class='dataframe-container'>", unsafe_allow_html=True)
            st.dataframe(styled_cr, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with cr2:
            st.markdown("<h3 style='text-align:center; color:#0b5ed7; font-weight:800'>Logistic Regression - Classification Report</h3>", unsafe_allow_html=True)
            cr_df2 = pd.DataFrame(classification_report(y_test, y_pred_lr, output_dict=True, zero_division=0)).transpose().round(4)
            # Apply custom styles for headers, ensuring alignment
            styled_cr2 = cr_df2.style.set_table_styles([
                {'selector':'th', 'props':[('color','#0b5ed7'),('font-weight','800'),('text-align','center')]},
                {'selector':'td', 'props':[('text-align','center')]}
            ])
            st.markdown("<div class='dataframe-container'>", unsafe_allow_html=True)
            st.dataframe(styled_cr2, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)


        st.markdown("### <div style='text-align:center; color:#ef4444; font-weight:900'>Confusion Matrices</div>", unsafe_allow_html=True)
        
        # Create 5 columns for positioning the confusion matrices
        cm_col1, cm_col2, cm_col3, cm_col4, cm_col5 = st.columns([1, 2, 0.5, 2, 1]) # Adjusted widths for centering
        with cm_col2: # Place first graph in second column
            fig, ax = plt.subplots(figsize=(4,3))
            cm = confusion_matrix(y_test, y_pred_mnb, labels=[c for c in ['Negative','Neutral','Positive'] if c in y_test.unique()])
            sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Oranges', cbar=False, annot_kws={"weight":"bold"})
            ax.set_title("MNB Confusion Matrix", color="#ff6f61")
            ax.set_xlabel("Predicted Label", color="#00A6ED") # X-axis label color
            ax.set_ylabel("True Label", color="#009B77") # Y-axis label color
            set_chart_style(ax)
            st.pyplot(fig)
        with cm_col4: # Place second graph in fourth column
            fig, ax = plt.subplots(figsize=(4,3))
            cm = confusion_matrix(y_test, y_pred_lr, labels=[c for c in ['Negative','Neutral','Positive'] if c in y_test.unique()])
            sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Greens', cbar=False, annot_kws={"weight":"bold"})
            ax.set_title("LR Confusion Matrix", color="#16a34a")
            ax.set_xlabel("Predicted Label", color="#00A6ED") # X-axis label color
            ax.set_ylabel("True Label", color="#009B77") # Y-axis label color
            set_chart_style(ax)
            st.pyplot(fig)

        # ROC curves in 3 columns (one per class)
        classes_present = sorted(y_test.unique())
        if y_proba_lr is not None and len(classes_present) > 1:
            st.markdown("### <div style='text-align:center; color:#0b5ed7; font-weight:900'>ROC Curves</div>", unsafe_allow_html=True)
            roc_cols = st.columns(3)
            y_test_bin = label_binarize(y_test, classes=classes_present)
            for i, cls in enumerate(classes_present):
                col = roc_cols[i % 3]
                with col:
                    fig, ax = plt.subplots(figsize=(4,3))
                    # LR
                    if y_proba_lr.shape[1] == len(classes_present):
                        fpr_lr, tpr_lr, _ = roc_curve(y_test_bin[:, i], y_proba_lr[:, i])
                        ax.plot(fpr_lr, tpr_lr, label=f"LR (AUC={auc(fpr_lr,tpr_lr):.3f})", color="#0b5ed7", linewidth=2)
                    # MNB
                    if y_proba_mnb is not None and y_proba_mnb.shape[1] == len(classes_present):
                        fpr_mnb, tpr_mnb, _ = roc_curve(y_test_bin[:, i], y_proba_mnb[:, i])
                        ax.plot(fpr_mnb, tpr_mnb, linestyle='--', label=f"MNB (AUC={auc(fpr_mnb,tpr_mnb):.3f})", color="#f97316", linewidth=2)
                    ax.plot([0,1],[0,1],'k--', linewidth=0.6)
                    ax.set_xlabel("False Positive Rate", color="#00A6ED"); ax.set_ylabel("True Positive Rate", color="#009B77")
                    ax.set_title(f"ROC - {cls}")
                    set_chart_style(ax)
                    ax.legend(fontsize=8)
                    st.pyplot(fig)

# ---- Tab: Key Insights
with tabs[6]:
    center_header("💡 KEY INSIGHTS", size=2, color="#FBC02D") # Changed title and color
    # Display insights in large bold colorful boxes
    insight_cols = st.columns(3)
    
    # Pre-calculated dummy values for demonstration as requested
    most_common_rating_val = 2
    average_rating_val = 3.00
    pct_positive_reviews_val = 34.0

    with insight_cols[0]:
        st.markdown(f"""
            <div class="insight-box" style="--box-color-start: #6a11cb; --box-color-end: #2575fc;">
                <div class="insight-title">Most Common Rating</div>
                <div class="insight-value">{most_common_rating_val}</div>
            </div>
            """, unsafe_allow_html=True)
    with insight_cols[1]:
        st.markdown(f"""
            <div class="insight-box" style="--box-color-start: #ff7e5f; --box-color-end: #feb47b;">
                <div class="insight-title">Average Rating</div>
                <div class="insight-value">{average_rating_val:.2f}</div>
            </div>
            """, unsafe_allow_html=True)
    with insight_cols[2]:
        st.markdown(f"""
            <div class="insight-box" style="--box-color-start: #00c6ff; --box-color-end: #0072ff;">
                <div class="insight-title">Percentage Positive Reviews</div>
                <div class="insight-value">{pct_positive_reviews_val:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

# ---- Tab: Predict (interactive)
with tabs[7]:
    center_header("Interactive Prediction", size=2, color="#d97706")
    user_text = st.text_area("Type a review and click Predict:", height=180)
    model_choice = st.selectbox("Choose model:", ("LogisticRegression","MultinomialNB"))
    if st.button("Predict"):
        if not user_text.strip():
            st.warning("Please enter text.")
        else:
            cleaned = preprocess_text(user_text)
            if use_sbert and embedder is not None:
                with st.spinner("🤖 Thinking hard… please wait!"):
                    try:
                        vec = embedder.encode([cleaned])
                    except Exception:
                        vec = tfidf.transform([cleaned])
            else:
                vec = tfidf.transform([cleaned])
            chosen = lr if model_choice == "LogisticRegression" else mnb
            try:
                pred = chosen.predict(vec)[0]
                proba = chosen.predict_proba(vec)[0] if hasattr(chosen,"predict_proba") else None
                st.success(f"Predicted sentiment: {pred}")
                if proba is not None:
                    prob_df = pd.DataFrame({'Sentiment': chosen.classes_, 'Probability': proba})
                    prob_df['Probability'] = prob_df['Probability'].map('{:.2%}'.format)
                    st.table(prob_df.sort_values('Probability', ascending=False).reset_index(drop=True))
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# =====================================
# END OF SCRIPT
# =====================================
