# app.py
from dotenv import load_dotenv
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
# ML/Forecasting Imports
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
import numpy as np
from prophet import Prophet
# Utility Imports
import requests
from io import BytesIO
import re
from datetime import datetime
import os
import spacy
import uuid
import warnings
import contextlib # Needed for contextlib.redirect_stdout

# --- GEMINI IMPORTS ---
from google import genai
from google.genai import types
load_dotenv()

# --- Suppress specific Scikit-learn and Prophet warnings for a professional look ---
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# ---------------------
# CONFIG & SETUP
# ---------------------

# Inject Custom CSS for a professional, modern, and CLEAN DARK MODE look
st.markdown("""
<style>
/* 1. Main Background and Font - Streamlit handles the overall body background */

/* 2. Customizing Streamlit Widgets */
.stButton>button {
    background-color: #4CAF50; /* Green primary button */
    color: white;
    border-radius: 8px;
    border: 1px solid #388E3C;
    padding: 10px 24px;
    font-size: 16px;
    transition: all 0.2s;
    font-weight: bold; /* Added emphasis */
}
.stButton>button:hover {
    background-color: #388E3C;
    border-color: #2E7D32;
}

/* 3. Header Styling */
h1 {
    color: #90CAF9; /* Light Blue for prominence */
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    text-align: center;
    border-bottom: 3px solid #1A237E; /* Darker accent line */
    padding-bottom: 10px;
    margin-bottom: 20px;
}
h2 {
    color: #BBDEFB; /* Lighter blue */
    padding-top: 10px;
}
h3 {
    color: #64B5F6; /* Medium light blue */
    border-left: 5px solid #1A237E;
    padding-left: 10px;
    font-size: 1.5em; /* Make sub-headers more prominent */
}

/* 4. Streamlit Metric Enhancements - *CRUCIAL FIX FOR DARK MODE* */
[data-testid="stMetric"] {
    background-color: #263238; /* Slightly lighter dark background (off-black) */
    padding: 15px 30px;
    border-radius: 10px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
    border: 1px solid #37474F;
    text-align: center;
    color: white; /* Ensure text is visible */
}
/* Ensure metric values and labels are visible and styled */
[data-testid="stMetricLabel"] {
    font-weight: bold;
    color: #B0BEC5; /* Light gray for labels */
    font-size: 1.1em;
}
[data-testid="stMetricValue"] {
    color: #90CAF9 !important; /* Prominent light blue for values */
    font-size: 1.8em !important; /* Make values stand out */
}

/* 5. Info/Success/Warning blocks (Containers/Alerts) */
/* The general container fix for dark mode visibility */
.stAlert, .stContainer, [data-testid="stVerticalBlock"] > div > div:nth-child(2) > div {
    background-color: #1E293B; /* Slightly lighter/bluer background for content blocks */
    border-radius: 8px;
    padding: 10px;
    border: 1px solid #334155;
}

/* Specific fix for the AI Assistant Response card */
div[data-testid="stMarkdown"] > div > div > div:has(> .stMarkdown) {
    background-color: #1E293B !important; /* Dark theme background for the response card */
    color: white !important; /* White text for readability */
    border: 1px solid #4CAF50 !important; /* Green border to indicate success/tip */
    padding: 15px !important;
}

/* 6. Sidebar styling */
.css-1d391kg { /* Target for the entire sidebar */
    background-color: #1A237E; /* Darker blue background for sidebar */
    padding: 20px;
    border-right: 2px solid #3F51B5;
    color: white;
}
.stRadio > label, .stSelectbox > label {
    color: white !important;
}

/* Cleanup for text inputs to align with dark theme */
[data-testid="textInputRoot"] > div:nth-child(2) > div:nth-child(1) {
    color: white !important;
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
}

</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="Digital Carbon Footprint Visualizer", page_icon="🌍", layout="wide")

# IMPORTANT: API Keys Configuration
OCR_API_KEY = os.getenv("OCR_API_KEY") # Assuming this is a static key for a third-party service

# --- CRITICAL: GEMINI SETUP (CACHED) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

@st.cache_resource(show_spinner="Initializing Gemini Client...")
def get_gemini_client(api_key):
    """Initializes and caches the Gemini client for the app's lifetime."""
    if not api_key or "YOUR_GEMINI_API_KEY" in api_key:
         st.error("Error: Gemini API key is missing or is the placeholder value.")
         return None
    try:
        # The client is created only once and remains open
        return genai.Client(api_key=api_key)
    except Exception as e:
        # st.error(f"Error initializing Gemini client: {e}. Check your GEMINI_API_KEY.")
        return None

# Use the cached function to get the client
gemini_client = get_gemini_client(GEMINI_API_KEY)

if gemini_client is None:
    st.warning("⚠️ Gemini client could not be initialized. AI Assistant features will be unavailable.")

# ---------------------
# MULTI-USER DATABASE SIMULATION
# ---------------------
@st.cache_resource(show_spinner=False)
def get_database():
    """Initializes global dictionaries for data and auth simulation."""
    # Key: User ID (string) -> Value: DataFrame of their history
    data_db = {}
    # Key: Username (string) -> Value: { 'password': '...', 'user_id': '...' }
    auth_db = {
        "testuser": {'password': 'testpassword', 'user_id': str(uuid.uuid4())[:8]},
        "admin": {'password': 'admin', 'user_id': str(uuid.uuid4())[:8]}
    }
    return data_db, auth_db 

_DATA_DB, _AUTH_DB = get_database()
DEFAULT_COLUMNS = ['Date', 'Total_Annual_CO2_kg', 'Category']

# * Load spaCy model only once *
@st.cache_resource(show_spinner=False)
def load_spacy_model():
    """Load the spacy model once for the app's duration."""
    try:
        # Suppress output during load
        with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f): 
             return spacy.load("en_core_web_sm")
    except OSError:
        # st.error("spaCy model 'en_core_web_sm' not found. Please run: python -m spacy download en_core_web_sm")
        return None

nlp = load_spacy_model()
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def send_email_alert(carbon_value, category):
    """Sends a Gmail alert using pre-configured credentials."""
    # Your Credentials
    sender_email = "tanuy3257@gmail.com"
    sender_password = "gzfb lmlb plzc znpn"
    recipient_email = "tanu46321@gmail.com"

    # Setup the email headers
    subject = "🚨 ALERT: High Digital Carbon Footprint Detected"
    body = f"""
    Hello,
    
    This is an automated alert from your Digital Carbon Footprint Visualizer.
    
    A high emission level has been recorded:
    - Total Annual CO2e: {carbon_value:,.2f} kg
    - AI Classification: {category}
    
    Please log in to your dashboard to review reduction strategies.
    
    Stay Green!
    """

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = recipient_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    try:
        # Connect to Gmail's SMTP server
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()  # Secure the connection
        server.login(sender_email, sender_password)
        server.send_message(msg)
        server.quit()
        return True, "Alert Email Sent!"
    except Exception as e:
        return False, f"Error: {str(e)}"

# ---------------------
# ADVANCED FEATURE: LOCATION-BASED FACTORS
# ---------------------
FACTORS_BY_REGION = {
    "Global Average (Baseline)": {
        "Emails": 0.004,       
        "Streaming": 0.036,    # (kg CO2e/hr)
        "Cloud Storage": 2,    # (kg CO2e/GB/year)
        "Video Calls": 0.25,   # (kg CO2e/hr)
        "Social Media": 1.2,   # (kg CO2e/hr)
        "Gaming": 3,           # (kg CO2e/hr)
        "Photos": 0.01         # (kg CO2e/photo/year)
    },
    "Low Carbon Grid (Nordics/France)": {
        "Emails": 0.004,
        "Streaming": 0.012,    
        "Cloud Storage": 0.8, 
        "Video Calls": 0.09,  
        "Social Media": 1.2,
        "Gaming": 1.0,         
        "Photos": 0.01
    },
    "High Carbon Grid (Coal/Fossil Fuel Heavy)": {
        "Emails": 0.004,
        "Streaming": 0.065,    
        "Cloud Storage": 3.8, 
        "Video Calls": 0.45,  
        "Social Media": 1.2,
        "Gaming": 5.5,         
        "Photos": 0.01
    }
}


# ---------------------
# SESSION STATE & AUTHENTICATION STATE
# ---------------------

# Authentication State
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_id' not in st.session_state:
    st.session_state.user_id = None
if 'username' not in st.session_state:
    st.session_state.username = None

# Application State (reset/loaded upon login)
if 'results' not in st.session_state:
    st.session_state.results = None
if 'ai_prediction' not in st.session_state:
    st.session_state.ai_prediction = None
if 'ai_tips' not in st.session_state:
    st.session_state.ai_tips = None
if 'feature_importance_analysis' not in st.session_state:
    st.session_state.feature_importance_analysis = None
if 'auto_values' not in st.session_state:
    st.session_state.auto_values = {}
if 'history_df' not in st.session_state:
    st.session_state.history_df = pd.DataFrame(columns=DEFAULT_COLUMNS)
if 'reduction_goal' not in st.session_state:
    st.session_state.reduction_goal = None
if 'goal_target_co2' not in st.session_state:
    st.session_state.goal_target_co2 = None
if 'goal_baseline_co2' not in st.session_state:
    st.session_state.goal_baseline_co2 = None 
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = ['emails_per_day', 'streaming_hours_per_day', 'cloud_storage_gb', 
                                     'video_calls_hours_per_week', 'social_hours_per_day', 
                                     'gaming_hours_per_week', 'photos_stored']
if 'gemini_chat' not in st.session_state:
    st.session_state.gemini_chat = []
if 'gemini_chat_session' not in st.session_state:
    st.session_state.gemini_chat_session = None


# ---------------------
# AUTHENTICATION FUNCTIONS
# ---------------------

def attempt_login(username, password):
    """Simulates checking credentials against the AUTH_DB."""
    if username in _AUTH_DB and _AUTH_DB[username]['password'] == password:
        st.session_state.logged_in = True
        st.session_state.username = username
        st.session_state.user_id = _AUTH_DB[username]['user_id']
        # Load user-specific data upon successful login
        load_history() 
        return True
    return False

def attempt_signup(username, password):
    """Simulates creating a new user entry."""
    if username in _AUTH_DB:
        return False, "Username already exists."
    
    if len(username) < 3 or len(password) < 6:
        return False, "Username must be 3+ characters, Password must be 6+ characters."

    # Create new user ID and store credentials (unhashed, for simulation only)
    new_user_id = str(uuid.uuid4())[:8]
    _AUTH_DB[username] = {'password': password, 'user_id': new_user_id}
    
    # Immediately log them in
    st.session_state.logged_in = True
    st.session_state.username = username
    st.session_state.user_id = new_user_id
    
    # Initialize empty history in the data DB
    _DATA_DB[new_user_id] = pd.DataFrame(columns=DEFAULT_COLUMNS)
    load_history()
    
    return True, f"Account created for {username}!"

def logout():
    """Clears all session state variables."""
    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.user_id = None
    # Reset application-specific state for a clean session
    st.session_state.results = None
    st.session_state.ai_prediction = None
    st.session_state.ai_tips = None
    st.session_state.feature_importance_analysis = None
    st.session_state.history_df = pd.DataFrame(columns=DEFAULT_COLUMNS)
    st.session_state.reduction_goal = None
    st.session_state.goal_target_co2 = None
    st.session_state.goal_baseline_co2 = None
    st.session_state.gemini_chat = []
    st.session_state.gemini_chat_session = None
    # Use a direct session key to control the page on re-run
    st.session_state['current_page'] = "Authentication" 
    st.rerun()

# ---------------------
# MULTI-USER DATA LOGIC
# ---------------------

def load_history():
    """Loads historical data from the simulated database for the current user."""
    user_id = st.session_state.user_id
    
    if user_id and user_id in _DATA_DB:
        df = _DATA_DB[user_id].copy() # Ensure we work with a copy
        df['Date'] = pd.to_datetime(df['Date'])
        st.session_state.history_df = df
    else:
        st.session_state.history_df = pd.DataFrame(columns=DEFAULT_COLUMNS)
        if user_id:
             _DATA_DB[user_id] = st.session_state.history_df.copy() # Initialize empty entry

def log_footprint(total_co2, category):
    """Adds the current result to the history and saves it to the simulated database."""
    user_id = st.session_state.user_id
    if not user_id: return 

    new_entry = pd.DataFrame([{
        'Date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'Total_Annual_CO2_kg': total_co2,
        'Category': category
    }])
    
    new_entry['Date'] = pd.to_datetime(new_entry['Date'])
    
    load_history() 
    current_df = st.session_state.history_df
    
    # Use pd.concat for reliable DataFrame appending
    current_df = pd.concat([current_df, new_entry], ignore_index=True)
    current_df = current_df.sort_values(by='Date', ascending=True).drop_duplicates(subset=['Date'], keep='last')
    
    _DATA_DB[user_id] = current_df.copy() # Save a copy to the DB
    st.session_state.history_df = current_df.copy() 

# --- CORE CALCULATION & ML FUNCTIONS ---

def get_badge(category):
    if category == "Low": return "🌱 Eco-Warrior"
    elif category == "Medium": return "⚡ Conscious User"
    else: return "🔴 Needs Improvement"

def extract_text_from_image_api(uploaded_file):
    # API key is critical here. Using os.devnull to suppress warning output from requests.
    with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):
        url = "https://api.ocr.space/parse/image"
        payload = {'apikey': OCR_API_KEY, 'language':'eng','isOverlayRequired': False, 'isTable': True} 
        image_bytes = uploaded_file.read()
        files = {'file': ('image.jpg', image_bytes)}
        try:
            response = requests.post(url, data=payload, files=files, timeout=120) 
            result = response.json()
        except Exception as e:
            st.error(f"Network error during OCR. Check connection or API key.")
            return ""
        
    if result.get("IsErroredOnProcessing"):
        # Log error internally but show a generic message
        # st.error(result.get("ErrorMessage") or result.get("ErrorDetails") or "Unknown OCR error.")
        return "" 
    
    parsed = result.get("ParsedResults")
    if not parsed: return ""
    full_text = "\n".join([r.get("ParsedText", "") for r in parsed]).strip()
    return full_text

def parse_bill_for_fields(text):
    guesses = {}
    t = text.lower()
    t = re.sub(r'[^\w\s\.\,\-\/\:]+', '', t) # Simpler cleaning
    num_pattern = r'(\d{1,3}(?:[,\.]\d{3})*(?:[,\.]\d+)?)'

    def extract_float(match):
        if not match or not match.group(1): return None
        s = match.group(1)
        # Handle common European decimal format (comma as decimal, dot as thousands)
        if s.count(',') == 1 and s.count('.') > 0 and s.find(',') > s.find('.'):
             s = s.replace('.', '').replace(',', '.')
        # Simple clean up for most formats
        s = s.replace(',', '') if s.count(',') > 1 else s.replace(',', '.') 
        s = s.replace('.', '') if s.count('.') > 1 else s
        try: return float(s)
        except ValueError: return None
        
    def extract_int(match):
        if not match or not match.group(1): return None
        try: return int(re.sub(r'[^\d]', '', match.group(1))) 
        except ValueError: return None

    field_map = {
        'emails_per_day': ('email', 'day', extract_int),
        'streaming_hours_per_day': ('stream', 'day', extract_float),
        'cloud_storage_gb': ('cloud', 'gb', extract_float),
        'video_calls_hours_per_week': ('video call', 'week', extract_float),
        'social_hours_per_day': ('social', 'day', extract_float),
        'gaming_hours_per_week': ('gaming', 'week', extract_float),
        'photos_stored': ('photo', 'stored', extract_int)
    }

    for key, (keyword, unit, extractor) in field_map.items():
        search_key = keyword.replace(' ', '.*?') 
        pattern1 = r'' + search_key + r'.?' + num_pattern + r'.?' + unit
        m = re.search(pattern1, t)
        if not m:
            pattern2 = r'' + num_pattern + r'.?' + search_key + r'.?' + unit
            m = re.search(pattern2, t)

        if m:
            value = extractor(m)
            # Only accept positive, non-zero values
            if value is not None and value > 0:
                guesses[key] = value
    
    return guesses 

def get_intent_from_query(query):
    if not nlp: return "general" 
    doc = nlp(query.lower())
    for token in doc:
        lemma = token.lemma_
        if 'email' in lemma: return "emails"
        if 'stream' in lemma or 'video' in lemma: return "streaming"
        if 'cloud' in lemma or 'storage' in lemma or 'file' in lemma: return "cloud storage"
        if 'call' in lemma or 'meeting' in lemma: return "video calls"
        if 'social' in lemma or 'instagram' in lemma or 'facebook' in lemma or 'tiktok' in lemma: return "social media"
        if 'game' in lemma or 'gaming' in lemma or 'console' in lemma: return "gaming"
        if 'photo' in lemma or 'picture' in lemma: return "photos"
    return "general"

def calculate_hypothetical_footprint(factors, **hypothetical_inputs):
    # Ensure all inputs are numeric and handle missing keys gracefully with default 0
    
    emails_per_day = hypothetical_inputs.get('emails_per_day', 0)
    streaming_hours_per_day = hypothetical_inputs.get('streaming_hours_per_day', 0.0)
    cloud_storage_gb = hypothetical_inputs.get('cloud_storage_gb', 0.0)
    video_calls_hours_per_week = hypothetical_inputs.get('video_calls_hours_per_week', 0.0)
    social_hours_per_day = hypothetical_inputs.get('social_hours_per_day', 0.0)
    gaming_hours_per_week = hypothetical_inputs.get('gaming_hours_per_week', 0.0)
    photos_stored = hypothetical_inputs.get('photos_stored', 0)
    
    emails_annual = emails_per_day * 365 * factors["Emails"]
    streaming_annual = streaming_hours_per_day * 365 * factors["Streaming"]
    storage_annual = cloud_storage_gb * factors["Cloud Storage"]
    video_calls_annual = video_calls_hours_per_week * 52 * factors["Video Calls"]
    social_annual = social_hours_per_day * 365 * factors["Social Media"]
    gaming_annual = gaming_hours_per_week * 52 * factors["Gaming"]
    photos_annual = photos_stored * factors["Photos"]

    annual_breakdown = {
        "Emails": emails_annual, "Streaming": streaming_annual, "Cloud Storage": storage_annual,
        "Video Calls": video_calls_annual, "Social Media": social_annual, "Gaming": gaming_annual, "Photos": photos_annual
    }
    total_annual = sum(annual_breakdown.values())
    df = pd.DataFrame([{"Category": k, "Annual_CO2_kg": v} for k, v in annual_breakdown.items()])
    return df, total_annual

@st.cache_resource(show_spinner=False)
def generate_and_train_models():
    # Model training logic remains robust and unchanged
    np.random.seed(42)
    N = 1000
    data = pd.DataFrame({
        'emails_per_day': np.random.randint(5, 300, N), 'streaming_hours_per_day': np.random.uniform(0.1, 5, N),
        'cloud_storage_gb': np.random.uniform(5, 5000, N), 'video_calls_hours_per_week': np.random.uniform(0, 20, N),
        'social_hours_per_day': np.random.uniform(0.5, 6, N), 'gaming_hours_per_week': np.random.uniform(0, 30, N),
        'photos_stored': np.random.randint(100, 50000, N)
    })
    factors = FACTORS_BY_REGION["Global Average (Baseline)"]
    data['Total_Annual_CO2_kg'] = (
        data['emails_per_day'] * 365 * factors["Emails"] + data['streaming_hours_per_day'] * 365 * factors["Streaming"] +
        data['cloud_storage_gb'] * factors["Cloud Storage"] + data['video_calls_hours_per_week'] * 52 * factors["Video Calls"] +
        data['social_hours_per_day'] * 365 * factors["Social Media"] + data['gaming_hours_per_week'] * 52 * factors["Gaming"] +
        data['photos_stored'] * factors["Photos"]
    )
    X = data.drop(columns=['Total_Annual_CO2_kg'])
    Y = data['Total_Annual_CO2_kg']
    regressor = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=8)
    regressor.fit(X, Y)
    Y_scaled = Y.values.reshape(-1, 1)
    # Silence KMeans initialization warning
    with warnings.catch_warnings():
         warnings.simplefilter("ignore")
         kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
         kmeans.fit(Y_scaled)
    centroids = sorted(kmeans.cluster_centers_.flatten())
    return regressor, kmeans, centroids

try:
    # Ensure models are trained, if not, initialize with dummy values
    st.session_state.regression_model, st.session_state.kmeans_model, st.session_state.kmeans_centroids = generate_and_train_models()
except Exception as e:
    st.error(f"Error training ML models. Functionality may be limited.")
    st.session_state.regression_model = None
    st.session_state.kmeans_model = None
    st.session_state.kmeans_centroids = [500, 2000, 5000] # Fallback centroids

def categorize_by_kmeans(total_co2_kg, centroids):
    if not centroids or len(centroids) < 3:
        if total_co2_kg < 500: return "Low"
        elif total_co2_kg < 2000: return "Medium"
        else: return "High"

    c_low, c_mid, c_high = sorted(centroids) 
    boundary1 = (c_low + c_mid) / 2
    boundary2 = (c_mid + c_high) / 2
    
    if total_co2_kg < boundary1: return "Low"
    elif total_co2_kg < boundary2: return "Medium"
    else: return "High"

def analyze_footprint(input_features_dict, actual_breakdown_df):
    total_co2 = actual_breakdown_df['Annual_CO2_kg'].sum()
    category = categorize_by_kmeans(total_co2, st.session_state.kmeans_centroids)
    breakdown = actual_breakdown_df.set_index('Category')['Annual_CO2_kg']
    
    feature_values = [input_features_dict.get(name, 0) for name in st.session_state.feature_names]

    predicted_co2 = 0
    if st.session_state.regression_model:
         try:
             predicted_co2 = st.session_state.regression_model.predict([feature_values])[0]
         except Exception:
             predicted_co2 = total_co2 # Fallback
    
    if total_co2 > 0:
        contribution = (breakdown / total_co2 * 100).sort_values(ascending=False)
        importance_analysis = {
            "category": category,
            "total_co2_predicted": predicted_co2, 
            "greatest_contributor": contribution.index[0],
            "contribution_percent": contribution.iloc[0]
        }
    else:
        importance_analysis = {"category": "Low", "total_co2_predicted": 0, "greatest_contributor": "None", "contribution_percent": 0}
    return importance_analysis

def ai_recommendation(category, greatest_contributor, contribution_percent):
    intro = f"Your biggest contributor is *{greatest_contributor}* (accounting for *{contribution_percent:.1f}%*). "
    tip = ""
    if greatest_contributor == "Streaming": tip = "Focus on reducing video quality (e.g., watch in 720p instead of 4K) and minimizing background autoplay. High-impact area."
    elif greatest_contributor == "Gaming": tip = "Limit your high-intensity gaming sessions or ensure your PC/console is always in energy-saving mode when idle. Consider cloud gaming's efficiency."
    elif greatest_contributor == "Cloud Storage": tip = "Spend 30 minutes deleting old, unused, or duplicate files (especially large videos or photos) from your cloud providers."
    elif greatest_contributor == "Video Calls": tip = "Turn off your camera and use audio-only mode for meetings where you don't need to be seen. This drastically cuts data transfer."
    elif greatest_contributor in ["Emails", "Social Media", "Photos"]: tip = "While smaller contributors, try unsubscribing from junk mail, limiting background app refresh for social media, or compressing large photo archives."
    
    if category == "Low": return f"*🌱 Eco-Warrior!* You have a low footprint. {intro} *Quick Tip:* {tip}"
    elif category == "Medium": return f"*⚡ Conscious User.* You're on the right track! {intro} *Next Step:* {tip}"
    else: return f"*🔴 Needs Immediate Improvement.* Your footprint is high. {intro} *Prioritize:* {tip}"

def forecast_footprint(df_history, forecast_period_days=180):
    if df_history.empty or len(df_history) < 5: return None
    # Prepare data for Prophet
    df_prophet = df_history[['Date', 'Total_Annual_CO2_kg']].rename(columns={'Date': 'ds', 'Total_Annual_CO2_kg': 'y'})
    df_prophet['ds'] = pd.to_datetime(df_prophet['ds'])
    df_prophet = df_prophet.dropna(subset=['ds']).sort_values('ds')
    if len(df_prophet) < 5: return None
    
    m = Prophet(seasonality_mode='multiplicative', daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False, interval_width=0.8)
    try: 
        # Suppress Prophet output during fit
        with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):
            m.fit(df_prophet)
    except Exception as e:
        # st.warning(f"Prophet model failed to fit. Data may be too uniform or sparse: {e}")
        return None

    future = m.make_future_dataframe(periods=forecast_period_days)
    forecast = m.predict(future)
    return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]


# ---------------------
# GEMINI CHAT LOGIC
# ---------------------
def initialize_gemini_chat_session():
    """Initializes the chat session with a system prompt."""
    global gemini_client
    if gemini_client is None:
        # Client initialization failed earlier or API key issue
        return
        
    system_prompt = (
        "You are the 'Green AI Assistant', an expert on the environmental impact and carbon footprint "
        "($\\text{CO}_2\\text{e}$) of digital activities (streaming, cloud, email, gaming, etc.). "
        "Your role is to provide friendly, concise, and actionable advice to help users reduce their digital footprint. "
        "When responding, maintain a supportive and informative tone. Keep answers focused on sustainability and digital eco-friendliness. "
        "You do not need to perform calculations; the application handles that. Focus on expert tips and general knowledge."
    )
    
    config = types.GenerateContentConfig(
        system_instruction=system_prompt
    )

    try:
        # Create a new chat session using the globally cached client
        st.session_state.gemini_chat_session = gemini_client.chats.create(
            model='gemini-2.5-flash',
            config=config,
        )
        # Clear chat history when session is created
        st.session_state.gemini_chat = []
        st.session_state.gemini_chat.append({"role": "assistant", "content": "Hello! I'm your *Green AI Assistant*  , Ask me anything about your digital carbon footprint or how to reduce it! 🌱"})

    except Exception as e:
        st.error(f"Failed to initialize chat session. Error: {e}")
        st.session_state.gemini_chat_session = None

def get_gemini_response(prompt):
    """Sends a user prompt to the active Gemini chat session."""
    if st.session_state.gemini_chat_session is None:
        # Attempt initialization if it failed before
        initialize_gemini_chat_session()
        if st.session_state.gemini_chat_session is None:
            return "I am currently unable to connect to the AI service. Please check the API key configuration."
            
    try:
        response = st.session_state.gemini_chat_session.send_message(prompt)
        return response.text
    except Exception as e:
        # This is where the original error was caught, and now should be resolved by caching the client.
        return f"An error occurred while getting the AI response: {e}"


# ---------------------
# SIDEBAR NAVIGATION & AUTHENTICATION
# ---------------------
st.sidebar.title("🚀 Navigation Panel")

# Initialize current_page in session state
if 'current_page' not in st.session_state:
    st.session_state['current_page'] = "Home"

if st.session_state.logged_in:
    st.sidebar.subheader("👤 User Session")
    st.sidebar.success(f"Welcome, *{st.session_state.username}*!")
    st.sidebar.caption(f"User ID: {st.session_state.user_id}")
    if st.sidebar.button("🔒 Logout", use_container_width=True):
        logout()
    st.sidebar.markdown("---")
    
    page_options = ["Home","Calculator","AI Assistant","Progress Tracker"]
    
else:
    page_options = ["Home", "Authentication"]

# Use the radio button to set the page in session state
selected_page = st.sidebar.radio("Select Module", page_options, index=page_options.index(st.session_state['current_page']) if st.session_state['current_page'] in page_options else 0)
st.session_state['current_page'] = selected_page
page = st.session_state['current_page'] # Use the session state variable

# ----------------------------------------------------
# 1. AUTHENTICATION PAGE
# ----------------------------------------------------
if page == "Authentication":
    st.title("🔐 User Login / Sign Up")
    
    st.info("Simulated Authentication: Use *testuser* / *testpassword* or create a new account.")

    # Custom styling for tabs to make them look more professional
    st.markdown("""
        <style>
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px; /* Space between tabs */
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 18px;
            color: #64B5F6; /* Text color */
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            color: #4CAF50; /* Active text color */
            border-bottom: 3px solid #4CAF50; /* Active bottom border */
        }
        </style>
    """, unsafe_allow_html=True)

    auth_tab, signup_tab = st.tabs(["Sign In", "Create Account"])

    with auth_tab:
        st.subheader("Sign In to Your Account")
        login_form = st.form(key='login_form', border=False)
        login_username = login_form.text_input("Username", key='login_user')
        login_password = login_form.text_input("Password", type='password', key='login_pass')
        login_button = login_form.form_submit_button("Sign In", use_container_width=True)

        if login_button:
            if attempt_login(login_username, login_password):
                st.success(f"Login successful! Redirecting to Home.")
                st.session_state.current_page = "Home"
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with signup_tab:
        st.subheader("Create a New Account")
        signup_form = st.form(key='signup_form', border=False)
        signup_username = signup_form.text_input("New Username", key='signup_user')
        signup_password = signup_form.text_input("New Password (6+ chars)", type='password', key='signup_pass')
        signup_button = signup_form.form_submit_button("Create Account", use_container_width=True)

        if signup_button:
            success, message = attempt_signup(signup_username, signup_password)
            if success:
                st.success(f"✅ {message} You are now logged in. Redirecting to Home.")
                st.session_state.current_page = "Home"
                st.rerun()
            else:
                st.error(f"❌ Account creation failed: {message}")

# ----------------------------------------------------
# 2. ENFORCED REDIRECTION FOR PRIVATE PAGES
# ----------------------------------------------------
elif page != "Home" and not st.session_state.logged_in:
    st.warning("🔒 Please log in via the *Authentication* page to access application features.")
    st.session_state.current_page = "Authentication"
    st.rerun()

# ----------------------------------------------------
# 3. APPLICATION PAGES
# ----------------------------------------------------
elif page=="Home":
    st.title("🌍 Digital Carbon Footprint Visualizer")
    
    st.container(border=True).markdown(
        """
        ### *Welcome to Your Personalized Sustainability Hub*
        
        This AI-Enhanced tool empowers you to measure, analyze, and minimize the $\\text{CO}_2\\text{e}$ emissions generated by your digital lifestyle, Take control of your virtual impact on the real world.
        """
    )
    
    st.subheader("📊 Core Features")
    
    col_feat1, col_feat2, col_feat3 = st.columns(3)
    
    with col_feat1:
        st.container(border=True).markdown("### *Calculator & OCR*")
        st.markdown("Instantly determine your annual digital $\\text{CO}_2\\text{e}$.")
        
    with col_feat2:
        st.container(border=True).markdown("### *AI-Driven Insights*")
        st.markdown("Receive personalized tips and optimization strategies.")
        
    with col_feat3:
        st.container(border=True).markdown("### *Predictive Tracking*")
        st.markdown("Set specific reduction goals and  predict your future $\\text{CO}_2\\text{e}$ trend.")
    
    st.markdown("---")
    if st.session_state.logged_in:
        st.markdown(f"*Quick Start:* Ready to calculate your footprint? Navigate to the *Calculator* module on the left.")


elif page=="Calculator":
    st.title("🧮 Carbon Footprint Calculator")
    
    col_upload, col_inputs = st.columns([1, 2])
    
    with col_upload:
        with st.container(border=True):
            st.subheader("📸 OCR Auto-Fill Tool")
            st.caption("Upload a screenshot of your digital usage (e.g., streaming hours, cloud storage bill) to automatically suggest inputs.")
            uploaded_file = st.file_uploader("Upload Image Bill/Screenshot", type=["png","jpg","jpeg"], key="calc_uploader")
            
            if uploaded_file:
                st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
                if st.button("🔍 Extract & Autofill", key="extract_btn", use_container_width=True):
                    with st.spinner('Extracting text and analyzing for metrics...'):
                        st.session_state.auto_values = {}
                        extracted_text = extract_text_from_image_api(uploaded_file)
                        
                        if extracted_text:
                            parsed_guesses = parse_bill_for_fields(extracted_text)
                            
                            if parsed_guesses:
                                st.session_state.auto_values.update(parsed_guesses)
                                filled_count = len(st.session_state.auto_values)
                                st.info(f"💡 Auto-fill suggestions found for *{filled_count}* fields. Scroll to Inputs.")
                            else:
                                st.warning("Could not automatically identify digital usage metrics. Please enter manually.")
                        else:
                            st.warning("OCR failed to extract usable text. Try a clearer image.")

    auto = st.session_state.get('auto_values',{})
    input_values = {}

    with col_inputs:
        with st.container(border=True):
            st.subheader("📍 Environmental Context")
            region = st.selectbox(
                "Grid Emission Factor",
                list(FACTORS_BY_REGION.keys()),
                key='region_select', 
                help="Your region's energy sources (renewable vs. fossil fuel) greatly change the carbon cost of data centers."
            )
            
            st.subheader("📈 Digital Activity Inputs")
            
            cols_input1, cols_input2 = st.columns(2)
            
            with cols_input1:
                input_values['emails_per_day'] = st.number_input("📧 Emails Sent/Received (Avg. per day)", min_value=0,value=int(auto.get('emails_per_day',0)),step=1)
                input_values['streaming_hours_per_day'] = st.number_input("🎬 Video Streaming (Hours per day)", min_value=0.0,value=float(auto.get('streaming_hours_per_day',0.0)),step=0.1)
                input_values['social_hours_per_day'] = st.number_input("📱 Social Media (Hours per day)",min_value=0.0,value=float(auto.get('social_hours_per_day',0.0)),step=0.1)
                input_values['photos_stored'] = st.number_input("📷 Photos Stored in Cloud (Estimate total)",min_value=0,value=int(auto.get('photos_stored',0)),step=1000)

            with cols_input2:
                input_values['cloud_storage_gb'] = st.number_input("☁️ Cloud Storage (Total GB used)", min_value=0.0,value=float(auto.get('cloud_storage_gb',0.0)),step=5.0)
                input_values['video_calls_hours_per_week'] = st.number_input("🎥 Video Calls (Hours per week)",min_value=0.0,value=float(auto.get('video_calls_hours_per_week',0.0)),step=0.1)
                input_values['gaming_hours_per_week'] = st.number_input("🎮 Gaming (Hours per week)",min_value=0.0,value=float(auto.get('gaming_hours_per_week',0.0)),step=0.1)
                st.markdown("---")
                calculate = st.button("✅ Calculate & Log Footprint", key="calculate_main", use_container_width=True, type="primary")


    factors = FACTORS_BY_REGION.get(region, FACTORS_BY_REGION["Global Average (Baseline)"])

    if calculate:
        # Clear auto-values after calculation so inputs revert to manual on next visit
        st.session_state.auto_values = {} 
        
        df_actual, total_actual = calculate_hypothetical_footprint(factors, **input_values)
        total_daily = total_actual/365
        
        analysis_results = analyze_footprint(input_values, df_actual)
        category = analysis_results['category']
        
        # Store results including inputs and factors for the What-If section
        st.session_state.results = (df_actual, total_actual, total_daily, input_values, factors) 
        st.session_state.ai_prediction = category
        st.session_state.feature_importance_analysis = analysis_results 
        
        st.session_state.ai_tips = ai_recommendation(
            category,
            analysis_results['greatest_contributor'],
            analysis_results['contribution_percent']
        )
        
        log_footprint(total_actual, category)
        
        # --- NEW EMAIL ALERT LOGIC ---
        if total_actual > 500:
            success, msg = send_email_alert(total_actual, category)
            if success:
                st.toast(f"🚀 Peak Value Alert: {msg}")
            else:
                st.error(f"📧 Alert failed: {msg}")
        
        st.balloons()
        st.toast('Calculation Complete! Check the Insights below!', icon='✅')

    if st.session_state.results:
        st.markdown("---")
        df_actual, total_actual, total_daily, actual_inputs, factors = st.session_state.results
        
        st.header("Results and AI Analysis")
        
        col1,col2,col3,col4 = st.columns(4)
        
        col1.metric("🌍 Total Annual CO₂e",f"{total_actual:,.2f} kg", help="Equivalent to CO₂ emissions generated by all your digital activities over one year.")
        col2.metric("📅 Avg Daily CO₂e",f"{total_daily:,.2f} kg")
        col3.metric("🌳 Trees Needed (Annual)",f"{total_actual/22:.1f}", help="Approximate number of trees needed to offset this annual footprint (using 22kg/tree/year average).")
        col4.metric("🤖 AI Category",st.session_state.ai_prediction)
        
        predicted_co2 = st.session_state.feature_importance_analysis['total_co2_predicted']
        
        st.info(f"*🏅 Your Eco Badge:* *{get_badge(st.session_state.ai_prediction)}* - Using {region} factors. (AI Model Estimate: {predicted_co2:,.0f} kg)")
        
        # --- Breakdown Chart ---
        st.subheader("Annual Emissions Breakdown by Activity")
        fig = px.bar(df_actual,x="Category",y="Annual_CO2_kg",color="Category",text_auto=".2f",
                     title="Carbon Footprint by Digital Activity",
                     template="plotly_dark", 
                     color_discrete_sequence=px.colors.qualitative.Plotly) 
        fig.update_layout(xaxis_title="",yaxis_title="kg CO₂e per year",title_x=0.1)
        st.plotly_chart(fig,use_container_width=True)
        
        
        # --- AI Tips and Download ---
        st.subheader("💡 AI-Driven Optimization Tips (ML Analysis)")
        st.markdown(f'<div style="background-color: #1E293B; padding: 15px; border-radius: 8px; border-left: 5px solid #64B5F6; color: white;">{st.session_state.ai_tips}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.download_button(
            "💾 Download Breakdown Data (CSV)", 
            df_actual.to_csv(index=False).encode('utf-8'),
            "carbon_breakdown.csv",
            "text/csv"
        )

        st.markdown("---")
        
        # ----------------------------------------------------
        # WHAT-IF SCENARIO SECTION
        # ----------------------------------------------------
        st.header("🔮 What-If Scenario: Footprint Optimization")
        st.markdown("Use the sliders below to explore the *potential $\\text{CO}_2\\text{e}$ savings* from reducing your high-impact activities. Your current inputs serve as the maximum values.")

        hypothetical_inputs = actual_inputs.copy()
        
        colA, colB = st.columns(2)
        
        with colA:
            hypothetical_inputs['streaming_hours_per_day'] = st.slider(
                "🎬 Reduce Streaming (hrs/day)", 
                min_value=0.0, max_value=float(actual_inputs['streaming_hours_per_day']), 
                value=float(actual_inputs['streaming_hours_per_day']) * 0.75 if float(actual_inputs['streaming_hours_per_day']) > 0 else 0.0, step=0.1, key='hypo_stream'
            )
            hypothetical_inputs['gaming_hours_per_week'] = st.slider(
                "🎮 Reduce Gaming (hrs/week)", 
                min_value=0.0, max_value=float(actual_inputs['gaming_hours_per_week']), 
                value=float(actual_inputs['gaming_hours_per_week']) * 0.75 if float(actual_inputs['gaming_hours_per_week']) > 0 else 0.0, step=0.1, key='hypo_gaming'
            )
            
            # FIX APPLIED HERE: Casting the calculated 'value' to int to match min/max_value
            hypothetical_inputs['emails_per_day'] = st.slider(
                "📧 Reduce Emails (per day)", 
                min_value=0, 
                max_value=int(actual_inputs['emails_per_day']), 
                value=int(int(actual_inputs['emails_per_day']) * 0.75) if int(actual_inputs['emails_per_day']) > 0 else 0, # <-- CRITICAL FIX
                step=1, 
                key='hypo_emails'
            )

        with colB:
            hypothetical_inputs['cloud_storage_gb'] = st.slider(
                "☁️ Reduce Cloud Storage (Total GB)", 
                min_value=0.0, max_value=float(actual_inputs['cloud_storage_gb']), 
                value=float(actual_inputs['cloud_storage_gb']) * 0.75 if float(actual_inputs['cloud_storage_gb']) > 0 else 0.0, step=5.0, key='hypo_cloud'
            )
            hypothetical_inputs['video_calls_hours_per_week'] = st.slider(
                "🎥 Reduce Video Calls (hrs/week)", 
                min_value=0.0, max_value=float(actual_inputs['video_calls_hours_per_week']), 
                value=float(actual_inputs['video_calls_hours_per_week']) * 0.75 if float(actual_inputs['video_calls_hours_per_week']) > 0 else 0.0, step=0.1, key='hypo_calls'
            )
            hypothetical_inputs['social_hours_per_day'] = st.slider(
                "📱 Reduce Social Media (hrs/day)", 
                min_value=0.0, max_value=float(actual_inputs['social_hours_per_day']), 
                value=float(actual_inputs['social_hours_per_day']) * 0.75 if float(actual_inputs['social_hours_per_day']) > 0 else 0.0, step=0.1, key='hypo_social'
            )
            
        # Ensure the other input (photos_stored) is included in the hypothetical calculation
        hypothetical_inputs['photos_stored'] = actual_inputs['photos_stored']


        df_hypo, total_hypo = calculate_hypothetical_footprint(factors, **hypothetical_inputs)
        
        st.markdown("#### Potential Impact Summary")
        
        col_hypo_metric, col_hypo_delta = st.columns([1, 1])
        
        with col_hypo_metric:
             st.container(border=True).metric("✨ New Annual Total CO₂e (kg)", f"{total_hypo:,.2f}")
        
        savings = total_actual - total_hypo
        percent_saved = (savings / total_actual) * 100 if total_actual > 0 else 0
        
        with col_hypo_delta:
            if savings > 0:
                st.container(border=True).metric(
                    "💰 Potential Annual Reduction", 
                    f"{-savings:,.2f} kg", 
                    delta=f"{percent_saved:.1f}% Reduction",
                    delta_color="inverse"
                )
            else:
                st.container(border=True).metric(
                    "Potential Annual Reduction", 
                    "No reduction applied."
                )

        st.subheader("Comparison: Actual vs. Hypothetical Footprint")
        
        df_actual['Scenario'] = 'Actual'
        df_hypo['Scenario'] = 'Hypothetical'
        df_comparison = pd.concat([df_actual, df_hypo])
        
        fig_comp = px.bar(df_comparison, x="Category", y="Annual_CO2_kg", color="Scenario", 
                          barmode='group', title="Activity Reduction Comparison",
                          template="plotly_dark", 
                          color_discrete_map={'Actual': '#90CAF9', 'Hypothetical': '#4CAF50'})
        fig_comp.update_layout(yaxis_title="kg CO₂e per year")
        st.plotly_chart(fig_comp, use_container_width=True)
        
# ----------------------------------------------------
# 4. AI ASSISTANT PAGE (Updated with Gemini Chat)
# ----------------------------------------------------
elif page=="AI Assistant":
    st.title("🤖 Green AI Assistant")
    
    st.container(border=True).markdown("""
        *Ask me anything* about the carbon impact of your digital life, energy grids, or sustainable tech. I provide quick, targeted, and dynamic advice.
        """)
    
    # Initialize chat session if it doesn't exist
    if st.session_state.gemini_chat_session is None:
        if gemini_client:
            initialize_gemini_chat_session()
        else:
            st.warning("AI features are disabled because the Gemini API key is missing or invalid.")
            
    # Display chat history
    for message in st.session_state.gemini_chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input and response logic
    if prompt := st.chat_input("Ask a question about your digital carbon footprint..."):
        # Display user message
        st.session_state.gemini_chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get and display AI response
        with st.spinner("Thinking..."):
            ai_response = get_gemini_response(prompt)
        
        st.session_state.gemini_chat.append({"role": "assistant", "content": ai_response})
        with st.chat_message("assistant"):
            st.markdown(ai_response)
            
        st.rerun() # Rerun to update the chat history cleanly


# ----------------------------------------------------
# 5. PROGRESS TRACKER PAGE
# ----------------------------------------------------
elif page=="Progress Tracker":
    st.title("📈 Progress & Goal Tracker with Prediction")
    
    load_history()
    df_history = st.session_state.history_df
    
    if df_history.empty or len(df_history) < 5: 
        st.warning("⚠️ *Data Required:* Please use the *Calculator* page to submit at least *5 footprint logs* over a period of time to enable historical analysis and predictive tracking.")
        st.session_state.reduction_goal = None
        st.session_state.goal_target_co2 = None
        st.session_state.goal_baseline_co2 = None
        
    else:
        df_history = df_history.sort_values(by='Date').reset_index(drop=True)
        baseline_co2_latest = df_history['Total_Annual_CO2_kg'].iloc[-1]
        current_co2 = baseline_co2_latest

        
        # --- Goal Setting Panel (Left Column) ---
        col_goal_setting, col_goal_status = st.columns([1, 2])
        
        with col_goal_setting:
            with st.container(border=True):
                st.subheader("🎯 Set Reduction Goal")
                
                # Using CO₂e for cleaner display
                st.markdown(f"*Latest CO₂e (Baseline):* *{baseline_co2_latest:,.0f} kg/year*")

                reduction_percentage = st.slider(
                    "Target Annual Reduction (%)",
                    min_value=0, max_value=50, 
                    value=st.session_state.reduction_goal if st.session_state.reduction_goal is not None else 10, step=5,
                    key='reduction_slider_tracker',
                    help="Set the percentage you aim to reduce your annual CO₂e."
                )
                
                target_co2_kg = baseline_co2_latest * (1 - (reduction_percentage / 100.0))
                # Using CO₂e for cleaner display
                st.markdown(f"*Calculated Target CO₂e:* *{target_co2_kg:,.0f} kg/year*")

                if st.button("Set/Update Goal", key='set_goal_btn', use_container_width=True):
                    st.session_state.reduction_goal = reduction_percentage
                    st.session_state.goal_target_co2 = target_co2_kg
                    st.session_state.goal_baseline_co2 = baseline_co2_latest 
                    st.success(f"✅ Goal set! Targeting *{reduction_percentage}%* reduction.")

        
        # --- Goal Visualization (Right Column) ---
        with col_goal_status:
            if st.session_state.reduction_goal is not None and st.session_state.goal_baseline_co2 > 0:
                st.subheader("Current Goal Progress")
                
                goal_target = st.session_state.goal_target_co2
                goal_baseline = st.session_state.goal_baseline_co2
                
                # Check for progress_range being zero to prevent division by zero
                progress_range = goal_baseline - goal_target
                
                # Determine progress
                if current_co2 <= goal_target:
                    progress_pct = 100.0
                elif progress_range <= 0: # If reduction target is 0% (goal_target = goal_baseline)
                    progress_pct = 0.0
                else:
                    achieved_reduction = goal_baseline - current_co2
                    progress_pct = np.clip((achieved_reduction / progress_range) * 100, 0, 100)
                
                
                st.progress(progress_pct / 100.0, text=f"*Progress Towards {st.session_state.reduction_goal}% Goal:* *{progress_pct:.1f}% Achieved*")

                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.metric("Goal Target", f"{goal_target:,.0f} kg")
                with col_m2:
                    st.metric("Latest Footprint", f"{current_co2:,.0f} kg")

                remaining_kg = current_co2 - goal_target
                with col_m3:
                    if remaining_kg <= 0:
                        st.metric("Status", "GOAL ACHIEVED 🎉", delta=f"{abs(remaining_kg):,.0f} kg Below Target", delta_color="inverse")
                    else:
                        st.metric("Status", "In Progress", delta=f"{remaining_kg:,.0f} kg Needed", delta_color="normal")
                    
            else:
                st.info("Set a reduction goal on the left to activate progress tracking visuals.")

        st.markdown("---")

        # --- Trend Analysis ---
        st.header("📊 Predictive Trend Analysis")
        
        # Calculate trend change
        if len(df_history) >= 2:
            previous_co2 = df_history['Total_Annual_CO2_kg'].iloc[-2]
            percentage_change = ((current_co2 - previous_co2) / previous_co2) * 100
            
            col_trend1, col_trend2 = st.columns(2)
            
            with col_trend1:
                st.metric(label="Latest Log Date", value=df_history['Date'].iloc[-1].strftime("%Y-%m-%d"))

            with col_trend2:
                if percentage_change < 0:
                    delta_text = f"{current_co2 - previous_co2:,.2f} kg ({abs(percentage_change):,.1f}%)"
                    st.metric(label="Change from Previous Log", value="Reduction 💪", delta=delta_text, delta_color="inverse")
                elif percentage_change > 0:
                    delta_text = f"+{current_co2 - previous_co2:,.2f} kg (+{percentage_change:,.1f}%)"
                    st.metric(label="Change from Previous Log", value="Increase 🚨", delta=delta_text, delta_color="normal")
                else:
                    st.metric(label="Change from Previous Log", value="No change")

        
        st.subheader("Historical and Forecasted Annual Footprint")
        
        # --- Prophet Forecasting ---
        forecast_period = st.select_slider("Forecast Horizon (Days)", options=[30, 90, 180, 365], value=180, help="Number of days to forecast into the future.")
        df_forecast = forecast_footprint(df_history, forecast_period)

        fig = px.line(df_history, x='Date', y='Total_Annual_CO2_kg', markers=True,
                      title="Total Annual CO2 Over Time",
                      labels={'Total_Annual_CO2_kg': 'Annual CO₂e (kg)'},
                      template="plotly_dark", 
                      color_discrete_sequence=['#90CAF9']) 
        
        if df_forecast is not None:
            # Add Forecast line
            fig.add_trace(go.Scatter(
                x=df_forecast['ds'], 
                y=df_forecast['yhat'], 
                name=r'Forecast ($\hat{y}$)', 
                line=dict(color='#FFD700', dash='dot') 
            ))
            # Add Confidence Interval (Uncertainty)
            fig.add_trace(go.Scatter(
                x=df_forecast['ds'],
                y=df_forecast['yhat_upper'],
                mode='lines',
                line=dict(width=0),
                showlegend=False
            ))
            fig.add_trace(go.Scatter(
                x=df_forecast['ds'],
                y=df_forecast['yhat_lower'],
                fill='tonexty',
                fillcolor='rgba(255, 215, 0, 0.1)', 
                mode='lines',
                line=dict(width=0),
                name='80% Confidence Interval'
            ))
            
            # --- Goal Prediction Analysis ---
            if st.session_state.goal_target_co2 is not None:
                goal_target = st.session_state.goal_target_co2
                final_forecasted_co2 = df_forecast['yhat'].iloc[-1]
                
                st.markdown("### 🔮 Goal Forecasting Result")
                
                forecast_date = df_forecast['ds'].iloc[-1].strftime("%Y-%m-%d")

                if final_forecasted_co2 < goal_target:
                    savings_over_target = goal_target - final_forecasted_co2
                    st.success(f"*🎉 Projected Success!* Based on your current trend, you are predicted to *EXCEED* your goal by *{savings_over_target:,.0f} kg* by *{forecast_date}*.")
                else:
                    miss_by = final_forecasted_co2 - goal_target
                    st.error(f"*🚨 Projected Miss.* If your current trend continues, you are predicted to *MISS* your goal by *{miss_by:,.0f} kg* by *{forecast_date}*.")
                    
                # Add the target line
                fig.add_hline(y=st.session_state.goal_target_co2, line_dash="dash", line_color="#4CAF50", 
                            annotation_text=f"Target Goal ({st.session_state.reduction_goal}%)", 
                            annotation_position="bottom right")
                            

        fig.update_xaxes(title_text="Date Logged / Forecasted", showgrid=False)
        fig.update_yaxes(title_text="Annual CO₂e (kg)")
        st.plotly_chart(fig, use_container_width=True)
        
        
        # --- Raw Data Expander ---
        with st.expander("📜 View Raw Historical Data"):
            st.dataframe(df_history.style.format({'Total_Annual_CO2_kg': "{:,.2f} kg"}), use_container_width=True)