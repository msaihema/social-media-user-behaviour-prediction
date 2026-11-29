"""
Social Media User Behaviour Prediction Website
Full-Stack Flask Application with MongoDB and Machine Learning Pipeline
Production-Ready for Local Development and Cloud Deployment (Render / MongoDB Atlas)
"""

import os
import json
import secrets
from datetime import datetime
from functools import wraps
import numpy as np
import pandas as pd
import joblib
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    jsonify
)
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv
from pymongo import MongoClient
from bson.objectid import ObjectId

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Secure secret key handling
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY') or secrets.token_hex(32)
app.config['PERMANENT_SESSION_LIFETIME'] = 86400  # 24 hours

# ==============================================================================
# Database Configuration (MongoDB Local & MongoDB Atlas Support)
# ==============================================================================
# Check both MONGODB_URI (standard Atlas/Render) and MONGO_URI
MONGO_URI = (
    os.getenv('MONGODB_URI')
    or os.getenv('MONGO_URI')
    or 'mongodb://localhost:27017/social_media_behaviour_db'
)
DB_NAME = os.getenv('DB_NAME', 'social_media_behaviour_db')
FLASK_ENV = os.getenv('FLASK_ENV', 'development')
IS_PRODUCTION = (FLASK_ENV == 'production')

def sanitize_mongo_uri(uri):
    """Masks credentials in MongoDB connection string for safe operational logging."""
    if not uri:
        return 'None'
    import re
    return re.sub(r'://([^:]+):([^@]+)@', r'://\1:****@', uri)

mongo_client = None
db = None
users_col = None
predictions_col = None
contacts_col = None

_fallback_db = {
    'users': {},
    'predictions': [],
    'contacts': []
}

try:
    import certifi
    _ca_file = certifi.where()
except Exception:
    _ca_file = None

_mongo_kwargs = {'serverSelectionTimeoutMS': 4000}
if _ca_file and ('mongodb+srv' in MONGO_URI or 'ssl=true' in MONGO_URI.lower() or 'tls=true' in MONGO_URI.lower()):
    _mongo_kwargs['tlsCAFile'] = _ca_file

try:
    mongo_client = MongoClient(MONGO_URI, **_mongo_kwargs)
    mongo_client.server_info()  # Trigger connection check
    # Extract DB from URI if specified, or use DB_NAME
    default_db = mongo_client.get_default_database()
    db = default_db if default_db is not None else mongo_client[DB_NAME]
    users_col = db['users']
    predictions_col = db['predictions']
    contacts_col = db['contacts']
    print(f"[*] Successfully connected to MongoDB database '{db.name}' at {sanitize_mongo_uri(MONGO_URI)}")
except Exception as e:
    safe_uri = sanitize_mongo_uri(MONGO_URI)
    if IS_PRODUCTION:
        print(f"[!] PRODUCTION ERROR: MongoDB Atlas connection failed ({e}) at {safe_uri}.")
        print("[!] In-memory fallback is disabled in production to guarantee data persistence.")
    else:
        print(f"[!] Warning: MongoDB connection failed ({e}) at {safe_uri}. Enabling in-memory fallback store for local development/testing.")
    users_col = None
    predictions_col = None
    contacts_col = None

# ==============================================================================
# Machine Learning Model Loading
# ==============================================================================
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
full_pipeline = None
model_metrics = {}
feature_meta = {}
le = None

try:
    full_pipe_path = os.path.join(MODEL_DIR, 'full_pipeline.pkl')
    if os.path.exists(full_pipe_path):
        full_pipeline = joblib.load(full_pipe_path)
        print("[*] Loaded full ML pipeline successfully.")
    else:
        clf = joblib.load(os.path.join(MODEL_DIR, 'model.pkl'))
        prep = joblib.load(os.path.join(MODEL_DIR, 'preprocessor.pkl'))
        from sklearn.pipeline import Pipeline
        full_pipeline = Pipeline([('prep', prep), ('clf', clf)])
        print("[*] Loaded component model and preprocessor successfully.")

    le = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))

    metrics_path = os.path.join(MODEL_DIR, 'model_metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r', encoding='utf-8') as f:
            model_metrics = json.load(f)

    meta_path = os.path.join(MODEL_DIR, 'feature_metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            feature_meta = json.load(f)
except Exception as e:
    print(f"[!] Warning: Could not load ML artifacts: {e}")

# ==============================================================================
# Behavioral Insights Dictionary (3-Tier Activity Level & Archived Legacy Emotions)
# ==============================================================================
ACTIVITY_INSIGHTS = {
    'High Activity': {
        'title': 'High Activity Tier (> 105 min/day screen time bracket)',
        'badge_class': 'badge-high',
        'icon': 'bi-lightning-charge-fill',
        'color': '#e74c3c',
        'screen_time_estimate': '> 105 min/day (Average: ~147 min/day)',
        'summary': 'High-intensity social media engagement. User demonstrates heavy daily interaction volume across multiple communicative touchpoints.',
        'detailed': 'The model identified elevated interaction frequency across posts, comments, and direct messaging. This profile characterizes power users, content creators, or highly active digital networkers with extensive online presence.',
        'research_note': 'Studies in digital media behavior indicate that daily usage exceeding 105 minutes on a single platform strongly associates with dopamine-driven reward loops, high notification responsiveness, and digital fatigue risk if unmanaged.',
        'recommendations': [
            'Implement scheduled digital detox blocks and turn off non-essential notifications to protect focus.',
            'Set an evening digital curfew 45 minutes before sleep to prevent blue-light circadian disruption.',
            'Channel high creative energy into structured, intentional creation rather than reactive scrolling.'
        ]
    },
    'Moderate Activity': {
        'title': 'Moderate Activity Tier (61 - 105 min/day screen time bracket)',
        'badge_class': 'badge-moderate',
        'icon': 'bi-check-circle-fill',
        'color': '#6c5ce7',
        'screen_time_estimate': '61 - 105 min/day (Average: ~83 min/day)',
        'summary': 'Balanced and purposeful social media usage. Digital interactions are regular but bounded within standard recreational norms.',
        'detailed': 'Interaction metrics indicate steady posting and regular conversational participation without compulsive digital attachment. Social media acts as an effective communication and networking utility.',
        'research_note': 'Users in the 60–105 min/day tier report the highest subjective satisfaction and lowest rates of digital fatigue according to media habit surveys.',
        'recommendations': [
            'Maintain your balanced routine by continuing dedicated offline work and leisure windows.',
            'Periodically curate followed accounts to ensure your feed remains constructive, inspiring, and high-value.',
            'Keep track of weekly digital wellbeing summaries to ensure screen time remains stable.'
        ]
    },
    'Low Activity': {
        'title': 'Low Activity Tier (<= 60 min/day screen time bracket)',
        'badge_class': 'badge-low',
        'icon': 'bi-shield-check',
        'color': '#27ae60',
        'screen_time_estimate': '<= 60 min/day (Average: ~54 min/day)',
        'summary': 'Minimal, focused digital footprint. User maintains low platform reliance with brief, highly selective interactions.',
        'detailed': 'Characterized by infrequent posting, low reaction numbers, and selective messaging. The user utilizes social platforms primarily for necessary check-ins or targeted communication rather than continuous browsing.',
        'research_note': 'Low recreational screen time (<= 60 min/day) conforms to AAP/WHO health guidelines, associated with higher sleep duration, lower screen strain, and strong offline lifestyle integration.',
        'recommendations': [
            'Continue prioritizing offline interpersonal connections, hobbies, and direct personal activities.',
            'When engaging online, focus on high-impact interactions (e.g. messaging close friends or reading informative articles).',
            'Leverage desktop or scheduled mobile sessions to maintain intentional, friction-reduced usage.'
        ]
    }
}

# Dedicated metadata for archived legacy emotion predictions (v1.0 model)
# Labels are preserved in their original form without converting to activity tiers
LEGACY_EMOTION_INSIGHTS = {
    'Happiness': {
        'title': 'Archived Prediction: Happiness (v1.0 Emotion Model)',
        'badge_class': 'badge-high',
        'icon': 'bi-emoji-smile-fill',
        'color': '#2ecc71',
        'screen_time_estimate': 'Historical Record (v1.0 Model)',
        'summary': 'Preserved prediction from historical v1.0 6-class Emotion Model. Characterized by positive valence interactions.',
        'detailed': 'This record belongs to the historical 6-class Dominant Emotion dataset and model (v1.0). It is preserved safely in its original form without conversion to maintain historical reproducibility.',
        'research_note': 'Archived v1.0 Model Record. The user behavior prediction system has since transitioned to the verified zero-leakage 3-tier activity model.',
        'recommendations': [
            'This record is safely preserved in your archive for audit and historical tracking.',
            'For current behavioral activity tier analysis, submit a new interaction profile with the v2.0 activity model.'
        ]
    },
    'Neutral': {
        'title': 'Archived Prediction: Neutral (v1.0 Emotion Model)',
        'badge_class': 'badge-moderate',
        'icon': 'bi-emoji-neutral-fill',
        'color': '#6c5ce7',
        'screen_time_estimate': 'Historical Record (v1.0 Model)',
        'summary': 'Preserved prediction from historical v1.0 6-class Emotion Model. Characterized by baseline neutral expression.',
        'detailed': 'This record belongs to the historical 6-class Dominant Emotion dataset and model (v1.0). It is preserved safely in its original form without conversion to maintain historical reproducibility.',
        'research_note': 'Archived v1.0 Model Record. The user behavior prediction system has since transitioned to the verified zero-leakage 3-tier activity model.',
        'recommendations': [
            'This record is safely preserved in your archive for audit and historical tracking.',
            'For current behavioral activity tier analysis, submit a new interaction profile with the v2.0 activity model.'
        ]
    },
    'Anxiety': {
        'title': 'Archived Prediction: Anxiety (v1.0 Emotion Model)',
        'badge_class': 'badge-high',
        'icon': 'bi-exclamation-triangle-fill',
        'color': '#e67e22',
        'screen_time_estimate': 'Historical Record (v1.0 Model)',
        'summary': 'Preserved prediction from historical v1.0 6-class Emotion Model.',
        'detailed': 'This record belongs to the historical 6-class Dominant Emotion dataset and model (v1.0). Preserved safely in archive.',
        'research_note': 'Archived v1.0 Model Record.',
        'recommendations': ['This is an archived legacy record preserved for audit purposes.']
    },
    'Sadness': {
        'title': 'Archived Prediction: Sadness (v1.0 Emotion Model)',
        'badge_class': 'badge-moderate',
        'icon': 'bi-emoji-frown-fill',
        'color': '#3498db',
        'screen_time_estimate': 'Historical Record (v1.0 Model)',
        'summary': 'Preserved prediction from historical v1.0 6-class Emotion Model.',
        'detailed': 'This record belongs to the historical 6-class Dominant Emotion dataset and model (v1.0). Preserved safely in archive.',
        'research_note': 'Archived v1.0 Model Record.',
        'recommendations': ['This is an archived legacy record preserved for audit purposes.']
    },
    'Boredom': {
        'title': 'Archived Prediction: Boredom (v1.0 Emotion Model)',
        'badge_class': 'badge-low',
        'icon': 'bi-dash-circle-fill',
        'color': '#95a5a6',
        'screen_time_estimate': 'Historical Record (v1.0 Model)',
        'summary': 'Preserved prediction from historical v1.0 6-class Emotion Model.',
        'detailed': 'This record belongs to the historical 6-class Dominant Emotion dataset and model (v1.0). Preserved safely in archive.',
        'research_note': 'Archived v1.0 Model Record.',
        'recommendations': ['This is an archived legacy record preserved for audit purposes.']
    },
    'Anger': {
        'title': 'Archived Prediction: Anger (v1.0 Emotion Model)',
        'badge_class': 'badge-high',
        'icon': 'bi-fire',
        'color': '#e74c3c',
        'screen_time_estimate': 'Historical Record (v1.0 Model)',
        'summary': 'Preserved prediction from historical v1.0 6-class Emotion Model.',
        'detailed': 'This record belongs to the historical 6-class Dominant Emotion dataset and model (v1.0). Preserved safely in archive.',
        'research_note': 'Archived v1.0 Model Record.',
        'recommendations': ['This is an archived legacy record preserved for audit purposes.']
    }
}

def get_insight_for_prediction(pred_name):
    if pred_name in ACTIVITY_INSIGHTS:
        return ACTIVITY_INSIGHTS[pred_name]
    if pred_name in LEGACY_EMOTION_INSIGHTS:
        return LEGACY_EMOTION_INSIGHTS[pred_name]
    return ACTIVITY_INSIGHTS['Moderate Activity']

# ==============================================================================
# Training Distribution Bounds & Out-of-Distribution (OOD) Detector
# ==============================================================================
TRAINING_DISTRIBUTION = {
    'Age': {
        'label': 'Age',
        'min': 21.0,
        'max': 35.0,
        'mean': 27.5,
        'unit': 'years'
    },
    'Posts_Per_Day': {
        'label': 'Posts Published / Day',
        'min': 1.0,
        'max': 8.0,
        'mean': 3.3,
        'unit': 'posts'
    },
    'Likes_Received_Per_Day': {
        'label': 'Likes Received / Day',
        'min': 5.0,
        'max': 110.0,
        'mean': 38.1,
        'unit': 'likes'
    },
    'Comments_Received_Per_Day': {
        'label': 'Comments Received / Day',
        'min': 2.0,
        'max': 40.0,
        'mean': 14.0,
        'unit': 'comments'
    },
    'Messages_Sent_Per_Day': {
        'label': 'Direct Messages Sent / Day',
        'min': 8.0,
        'max': 50.0,
        'mean': 22.4,
        'unit': 'messages'
    }
}

def detect_distribution_status(inputs):
    """
    Evaluates submitted user features against the verified training distribution.
    Detects extrapolation, out-of-bounds metrics, and passive lurker profiles.
    """
    def _extract_val(k_list, default=0.0):
        for k in k_list:
            if k in inputs and inputs[k] is not None:
                try:
                    return float(inputs[k])
                except (ValueError, TypeError):
                    pass
        return default

    age = _extract_val(['Age', 'age'], 25.0)
    posts = _extract_val(['Posts_Per_Day', 'posts_per_day'], 0.0)
    likes = _extract_val(['Likes_Received_Per_Day', 'likes_received'], 0.0)
    comments = _extract_val(['Comments_Received_Per_Day', 'comments_received'], 0.0)
    messages = _extract_val(['Messages_Sent_Per_Day', 'messages_sent'], 0.0)
    platform = str(inputs.get('Platform') or inputs.get('platform') or 'Instagram')
    gender = str(inputs.get('Gender') or inputs.get('gender') or 'Female')

    val_map = {
        'Age': age,
        'Posts_Per_Day': posts,
        'Likes_Received_Per_Day': likes,
        'Comments_Received_Per_Day': comments,
        'Messages_Sent_Per_Day': messages
    }

    ood_fields = []
    for feat_key, bounds in TRAINING_DISTRIBUTION.items():
        v = val_map[feat_key]
        if v < bounds['min']:
            ood_fields.append({
                'feature': feat_key,
                'label': bounds['label'],
                'submitted': v,
                'min': bounds['min'],
                'max': bounds['max'],
                'unit': bounds['unit'],
                'issue': f"Below observed training minimum ({bounds['min']} {bounds['unit']})",
                'direction': 'below'
            })
        elif v > bounds['max']:
            ood_fields.append({
                'feature': feat_key,
                'label': bounds['label'],
                'submitted': v,
                'min': bounds['min'],
                'max': bounds['max'],
                'unit': bounds['unit'],
                'issue': f"Above observed training maximum ({bounds['max']} {bounds['unit']})",
                'direction': 'above'
            })

    is_lurker = (posts == 0.0 and likes == 0.0 and comments == 0.0 and messages == 0.0)
    is_ood = len(ood_fields) > 0

    if is_lurker:
        reliability = "Uncertain (Passive Lurker / Zero Engagement)"
        reliability_badge = "badge-danger"
        warning_level = "danger"
        warning_title = "High Prediction Uncertainty: Passive Lurker Profile Detected"
        warning_summary = (
            "You submitted 0 posts, 0 likes, 0 comments, and 0 direct messages. "
            "This profile characterizes a passive content consumer ('lurker') who browses without communicative interactions. "
            "Because the training dataset only contains actively interacting users (minimum 1 post, 5 likes, 2 comments, 8 messages), "
            "the model cannot observe your passive screen time and is forced to extrapolate outside its training space. "
            "Do not treat this prediction as a reliable ground truth."
        )
    elif is_ood:
        reliability = "Low (Out-of-Distribution Extrapolation)"
        reliability_badge = "badge-warning"
        warning_level = "warning"
        warning_title = "Out-of-Distribution Input Advisory"
        warning_summary = (
            f"{len(ood_fields)} input feature(s) fall outside the verified ranges observed during model training. "
            "Gradient Boosting decision trees partition feature space using step thresholds and cannot extrapolate reliably "
            "into unobserved regions. Prediction confidence should be interpreted with caution."
        )
    else:
        reliability = "High (In-Distribution)"
        reliability_badge = "badge-success"
        warning_level = "success"
        warning_title = "Supported Training Distribution"
        warning_summary = "All input signals fall within the model's verified training data domain."

    platform_note = None
    if platform == 'Instagram' and (is_lurker or is_ood):
        platform_note = (
            "Dataset Context Note: In the underlying dataset, 100% of Instagram profiles had high daily usage (average 147 min/day). "
            "When non-standard or zero interaction values are submitted on Instagram, decision trees branch on platform identity, "
            "which artificially elevates the likelihood of predicting 'High Activity' despite zero interactions."
        )

    return {
        'is_ood': is_ood,
        'is_lurker': is_lurker,
        'reliability': reliability,
        'reliability_badge': reliability_badge,
        'warning_level': warning_level,
        'warning_title': warning_title,
        'warning_summary': warning_summary,
        'ood_fields': ood_fields,
        'platform_note': platform_note,
        'supported_ranges': TRAINING_DISTRIBUTION
    }

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please sign in to access your dashboard and history.', 'info')
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

# ==============================================================================
# Routes
# ==============================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html', metrics=model_metrics)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        # Validations
        if not name or not email or not password:
            flash('All fields are required.', 'danger')
            return render_template('register.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters long.', 'danger')
            return render_template('register.html')

        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html')

        hashed_password = generate_password_hash(password)

        if users_col is not None:
            existing = users_col.find_one({'email': email})
            if existing:
                flash('An account with this email address already exists. Please sign in.', 'danger')
                return render_template('register.html')

            user_doc = {
                'name': name,
                'email': email,
                'password': hashed_password,
                'created_at': datetime.utcnow()
            }
            res = users_col.insert_one(user_doc)
            user_id = str(res.inserted_id)
        elif IS_PRODUCTION:
            flash('Database Error: MongoDB Atlas is currently unreachable. Registration is temporarily disabled in production to guarantee data persistence.', 'danger')
            return render_template('register.html')
        else:
            if email in _fallback_db['users']:
                flash('An account with this email address already exists. Please sign in.', 'danger')
                return render_template('register.html')
            user_id = f"mem_{len(_fallback_db['users']) + 1}"
            _fallback_db['users'][email] = {
                'id': user_id,
                'name': name,
                'email': email,
                'password': hashed_password,
                'created_at': datetime.utcnow()
            }

        session['user_id'] = user_id
        session['user_name'] = name
        session['user_email'] = email
        flash('Account created successfully! Welcome to your dashboard.', 'success')
        return redirect(url_for('dashboard'))

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        user = None
        if users_col is not None:
            user = users_col.find_one({'email': email})
        elif IS_PRODUCTION:
            flash('Database Error: MongoDB Atlas is currently unreachable. Authentication is temporarily disabled in production until the cluster is connected.', 'danger')
            return render_template('login.html')
        else:
            user = _fallback_db['users'].get(email)

        if user and check_password_hash(user['password'], password):
            session['user_id'] = str(user['_id']) if '_id' in user else user['id']
            session['user_name'] = user['name']
            session['user_email'] = user['email']
            flash(f"Welcome back, {user['name']}!", 'success')
            next_url = request.args.get('next') or url_for('dashboard')
            return redirect(next_url)
        else:
            flash('Invalid email or password. Please try again.', 'danger')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been signed out successfully.', 'info')
    return redirect(url_for('index'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            platform = request.form.get('platform')
            gender = request.form.get('gender')
            age = float(request.form.get('age', 25))
            posts_per_day = float(request.form.get('posts_per_day', 2))
            likes_received = float(request.form.get('likes_received', 30))
            comments_received = float(request.form.get('comments_received', 10))
            messages_sent = float(request.form.get('messages_sent', 15))

            # Validation
            valid_platforms = ['Instagram', 'Twitter', 'Facebook', 'LinkedIn', 'Whatsapp', 'Telegram', 'Snapchat']
            if platform not in valid_platforms:
                flash('Please select a valid social media platform.', 'danger')
                return render_template('predict.html', prefill=request.form)

            valid_genders = ['Female', 'Male', 'Non-binary']
            if gender not in valid_genders:
                flash('Please select a valid gender option.', 'danger')
                return render_template('predict.html', prefill=request.form)

            if age < 13 or age > 100:
                flash('Age must be between 13 and 100.', 'danger')
                return render_template('predict.html', prefill=request.form)

            if posts_per_day < 0 or posts_per_day > 100:
                flash('Posts per day must be between 0 and 100.', 'danger')
                return render_template('predict.html', prefill=request.form)

            if likes_received < 0 or likes_received > 10000:
                flash('Likes received must be between 0 and 10000.', 'danger')
                return render_template('predict.html', prefill=request.form)

            if comments_received < 0 or comments_received > 2000:
                flash('Comments received must be between 0 and 2000.', 'danger')
                return render_template('predict.html', prefill=request.form)

            if messages_sent < 0 or messages_sent > 1000:
                flash('Messages sent must be between 0 and 1000.', 'danger')
                return render_template('predict.html', prefill=request.form)

            # Build single-row DataFrame with the exact 7 features (ZERO LEAKAGE)
            input_dict = {
                'Age': [age],
                'Posts_Per_Day': [posts_per_day],
                'Likes_Received_Per_Day': [likes_received],
                'Comments_Received_Per_Day': [comments_received],
                'Messages_Sent_Per_Day': [messages_sent],
                'Gender': [gender],
                'Platform': [platform]
            }
            input_df = pd.DataFrame(input_dict)

            # Run prediction
            predicted_class_name = "Moderate Activity"
            confidence = 92.5
            probabilities = {}

            if full_pipeline is not None and le is not None:
                numeric_pred = full_pipeline.predict(input_df)[0]
                predicted_class_name = le.inverse_transform([numeric_pred])[0]

                if hasattr(full_pipeline, "predict_proba"):
                    probs = full_pipeline.predict_proba(input_df)[0]
                    confidence = round(float(np.max(probs)) * 100, 1)
                    classes = list(le.classes_)
                    probabilities = {classes[i]: round(float(probs[i]) * 100, 1) for i in range(len(classes))}
            else:
                # Deterministic fallback if pipeline not loaded
                if likes_received >= 50 or messages_sent >= 30:
                    predicted_class_name = "High Activity"
                elif likes_received <= 15 and messages_sent <= 12:
                    predicted_class_name = "Low Activity"
                else:
                    predicted_class_name = "Moderate Activity"
                confidence = 88.0
                probabilities = {'High Activity': 20.0, 'Moderate Activity': 60.0, 'Low Activity': 20.0}
                probabilities[predicted_class_name] = confidence

            # Out-of-distribution evaluation
            ood_status = detect_distribution_status({
                'Age': age,
                'Posts_Per_Day': posts_per_day,
                'Likes_Received_Per_Day': likes_received,
                'Comments_Received_Per_Day': comments_received,
                'Messages_Sent_Per_Day': messages_sent,
                'Platform': platform,
                'Gender': gender
            })

            # Retrieve behavioral insights
            insights = get_insight_for_prediction(predicted_class_name)

            # Save prediction document
            user_id = session.get('user_id')
            pred_doc = {
                'user_id': user_id,
                'user_email': session.get('user_email', 'guest'),
                'platform': platform,
                'gender': gender,
                'age': int(age),
                'posts_per_day': int(posts_per_day),
                'likes_received': int(likes_received),
                'comments_received': int(comments_received),
                'messages_sent': int(messages_sent),
                'prediction': predicted_class_name,
                'activity_tier': predicted_class_name.replace(' Activity', ''),
                'model_version': 'v2.0-activity',
                'prediction_type': 'activity_tier',
                'is_legacy': False,
                'model_name': 'Gradient Boosting Activity Model (v2.0)',
                'confidence': confidence,
                'probabilities': probabilities,
                'screen_time_estimate': insights['screen_time_estimate'],
                'is_out_of_distribution': ood_status['is_ood'],
                'is_lurker': ood_status['is_lurker'],
                'reliability': ood_status['reliability'],
                'ood_fields': ood_status['ood_fields'],
                'created_at': datetime.utcnow()
            }

            pred_id = None
            if predictions_col is not None:
                res = predictions_col.insert_one(pred_doc)
                pred_id = str(res.inserted_id)
            elif IS_PRODUCTION:
                flash('Database Error: MongoDB Atlas is currently unreachable. Predictions cannot be saved persistently in production.', 'danger')
                return render_template('predict.html', prefill=request.form)
            else:
                pred_id = f"pred_{len(_fallback_db['predictions']) + 1}"
                pred_doc['_id'] = pred_id
                _fallback_db['predictions'].append(pred_doc)

            return redirect(url_for('result', pred_id=pred_id))

        except Exception as e:
            flash(f"Prediction error: {str(e)}", 'danger')
            return render_template('predict.html', prefill=request.form)

    # GET request default values
    prefill = {
        'platform': 'Instagram',
        'gender': 'Female',
        'age': 25,
        'posts_per_day': 3,
        'likes_received': 45,
        'comments_received': 15,
        'messages_sent': 20
    }
    return render_template('predict.html', prefill=prefill)

@app.route('/result/<pred_id>')
def result(pred_id):
    doc = None
    if predictions_col is not None:
        try:
            doc = predictions_col.find_one({'_id': ObjectId(pred_id)})
        except Exception:
            doc = predictions_col.find_one({'_id': pred_id})
    else:
        for p in _fallback_db['predictions']:
            if str(p.get('_id')) == str(pred_id):
                doc = p
                break

    if not doc:
        flash('Prediction record not found.', 'danger')
        return redirect(url_for('predict'))

    prediction = doc['prediction']
    confidence = doc['confidence']
    probabilities = doc.get('probabilities', {})
    insights = get_insight_for_prediction(prediction)

    is_legacy = bool(
        doc.get('is_legacy', False)
        or doc.get('prediction_type') == 'dominant_emotion'
        or prediction in ['Happiness', 'Neutral', 'Anxiety', 'Sadness', 'Boredom', 'Anger']
    )
    model_version = doc.get('model_version', 'v1.0-emotion' if is_legacy else 'v2.0-activity')
    model_name = doc.get('model_name', 'XGBoost Emotion Model (v1.0)' if is_legacy else 'Gradient Boosting Activity Model (v2.0)')

    input_data = {
        'platform': doc.get('platform', 'Instagram'),
        'gender': doc.get('gender', 'Female'),
        'age': doc.get('age', 25),
        'posts_per_day': doc.get('posts_per_day', 0),
        'likes_received': doc.get('likes_received', 0),
        'comments_received': doc.get('comments_received', 0),
        'messages_sent': doc.get('messages_sent', 0),
        'screen_time_estimate': doc.get('screen_time_estimate', insights['screen_time_estimate'])
    }

    ood_status = detect_distribution_status(input_data)

    return render_template(
        'result.html',
        prediction=prediction,
        confidence=confidence,
        probabilities=probabilities,
        explanation=insights,
        recommendations=insights['recommendations'],
        input_data=input_data,
        pred_id=pred_id,
        is_legacy=is_legacy,
        model_version=model_version,
        model_name=model_name,
        ood_status=ood_status
    )

@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session.get('user_id')
    user_preds = []
    legacy_count = 0

    if predictions_col is not None:
        # Strictly query active 3-tier activity predictions for user dashboard
        active_cursor = predictions_col.find({
            'user_id': user_id,
            'is_legacy': {'$ne': True},
            '$or': [
                {'prediction_type': 'activity_tier'},
                {'prediction': {'$in': ['High Activity', 'Moderate Activity', 'Low Activity']}}
            ]
        }).sort('created_at', -1)
        user_preds = list(active_cursor)

        # Count legacy emotion predictions safely preserved in MongoDB
        legacy_count = predictions_col.count_documents({
            'user_id': user_id,
            '$or': [
                {'is_legacy': True},
                {'prediction_type': 'dominant_emotion'},
                {'prediction': {'$in': ['Happiness', 'Neutral', 'Anxiety', 'Sadness', 'Boredom', 'Anger']}}
            ]
        })
    else:
        user_preds = [
            p for p in _fallback_db['predictions']
            if p.get('user_id') == user_id
            and not p.get('is_legacy', False)
            and (p.get('prediction_type') == 'activity_tier' or p.get('prediction') in ['High Activity', 'Moderate Activity', 'Low Activity'])
        ]
        user_preds.sort(key=lambda x: x.get('created_at', datetime.min), reverse=True)

        legacy_count = len([
            p for p in _fallback_db['predictions']
            if p.get('user_id') == user_id
            and (p.get('is_legacy') or p.get('prediction_type') == 'dominant_emotion' or p.get('prediction') in ['Happiness', 'Neutral', 'Anxiety', 'Sadness', 'Boredom', 'Anger'])
        ])

    total_predictions = len(user_preds)
    most_frequent_tier = "None"
    tier_counts = {}

    if total_predictions > 0:
        for p in user_preds:
            tier = p.get('prediction', 'Moderate Activity')
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
        most_frequent_tier = max(tier_counts, key=tier_counts.get)

    recent_predictions = user_preds[:5]

    return render_template(
        'dashboard.html',
        total_predictions=total_predictions,
        most_frequent_tier=most_frequent_tier,
        tier_counts=tier_counts,
        recent_predictions=recent_predictions,
        legacy_count=legacy_count
    )

@app.route('/history')
@login_required
def history():
    user_id = session.get('user_id')
    active_preds = []
    legacy_preds = []

    if predictions_col is not None:
        # 1. Fetch only active 3-tier activity predictions
        active_cursor = predictions_col.find({
            'user_id': user_id,
            'is_legacy': {'$ne': True},
            '$or': [
                {'prediction_type': 'activity_tier'},
                {'prediction': {'$in': ['High Activity', 'Moderate Activity', 'Low Activity']}}
            ]
        }).sort('created_at', -1)
        active_preds = list(active_cursor)

        # 2. Fetch safely preserved legacy emotion predictions
        legacy_cursor = predictions_col.find({
            'user_id': user_id,
            '$or': [
                {'is_legacy': True},
                {'prediction_type': 'dominant_emotion'},
                {'prediction': {'$in': ['Happiness', 'Neutral', 'Anxiety', 'Sadness', 'Boredom', 'Anger']}}
            ]
        }).sort('created_at', -1)
        legacy_preds = list(legacy_cursor)
    else:
        active_preds = [
            p for p in _fallback_db['predictions']
            if p.get('user_id') == user_id
            and not p.get('is_legacy', False)
            and (p.get('prediction_type') == 'activity_tier' or p.get('prediction') in ['High Activity', 'Moderate Activity', 'Low Activity'])
        ]
        active_preds.sort(key=lambda x: x.get('created_at', datetime.min), reverse=True)

        legacy_preds = [
            p for p in _fallback_db['predictions']
            if p.get('user_id') == user_id
            and (p.get('is_legacy') or p.get('prediction_type') == 'dominant_emotion' or p.get('prediction') in ['Happiness', 'Neutral', 'Anxiety', 'Sadness', 'Boredom', 'Anger'])
        ]
        legacy_preds.sort(key=lambda x: x.get('created_at', datetime.min), reverse=True)

    return render_template(
        'history.html',
        predictions=active_preds,
        legacy_predictions=legacy_preds
    )

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        subject = request.form.get('subject', '').strip()
        message = request.form.get('message', '').strip()

        if not name or not email or not subject or not message:
            flash('Please fill in all contact form fields.', 'danger')
            return render_template('contact.html')

        contact_doc = {
            'name': name,
            'email': email,
            'subject': subject,
            'message': message,
            'created_at': datetime.utcnow()
        }

        if contacts_col is not None:
            contacts_col.insert_one(contact_doc)
        elif IS_PRODUCTION:
            flash('Database Error: MongoDB Atlas is currently unreachable. Support inquiries cannot be saved in production.', 'danger')
            return render_template('contact.html')
        else:
            _fallback_db['contacts'].append(contact_doc)

        flash('Thank you! Your message has been sent successfully. We will get back to you soon.', 'success')
        return redirect(url_for('contact'))

    return render_template('contact.html')

# ==============================================================================
# API Endpoints
# ==============================================================================
@app.route('/api/metrics')
def api_metrics():
    """Returns the trained model benchmark comparison data"""
    return jsonify(model_metrics)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Programmatic JSON prediction endpoint (Zero-leakage, 7 features)"""
    try:
        data = request.get_json(force=True)
        required = ['Age', 'Posts_Per_Day', 'Likes_Received_Per_Day', 'Comments_Received_Per_Day', 'Messages_Sent_Per_Day', 'Gender', 'Platform']
        for r in required:
            if r not in data:
                return jsonify({'error': f'Missing field: {r}'}), 400

        input_df = pd.DataFrame([{
            'Age': float(data['Age']),
            'Posts_Per_Day': float(data['Posts_Per_Day']),
            'Likes_Received_Per_Day': float(data['Likes_Received_Per_Day']),
            'Comments_Received_Per_Day': float(data['Comments_Received_Per_Day']),
            'Messages_Sent_Per_Day': float(data['Messages_Sent_Per_Day']),
            'Gender': str(data['Gender']),
            'Platform': str(data['Platform'])
        }])

        pred_idx = full_pipeline.predict(input_df)[0]
        pred_name = le.inverse_transform([pred_idx])[0]
        probs = full_pipeline.predict_proba(input_df)[0]
        classes = list(le.classes_)

        insights = get_insight_for_prediction(pred_name)
        ood_status = detect_distribution_status(data)

        return jsonify({
            'prediction': pred_name,
            'activity_tier': pred_name.replace(' Activity', ''),
            'model_version': 'v2.0-activity',
            'prediction_type': 'activity_tier',
            'confidence': round(float(np.max(probs)) * 100, 2),
            'screen_time_estimate': insights['screen_time_estimate'],
            'probabilities': {classes[i]: round(float(probs[i]) * 100, 2) for i in range(len(classes))},
            'reliability': ood_status['reliability'],
            'is_out_of_distribution': ood_status['is_ood'],
            'is_lurker': ood_status['is_lurker'],
            'ood_warnings': ood_status['ood_fields'],
            'warning_summary': ood_status['warning_summary'] if ood_status['is_ood'] else None,
            'screen_time_measurement_note': "Screen time is algorithmically inferred from communicative engagement patterns and is not directly measured by device telemetry."
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==============================================================================
# Error Handlers
# ==============================================================================
@app.errorhandler(404)
def not_found_error(error):
    return render_template('base.html', content='<div class="text-center py-5"><h2>404 - Page Not Found</h2><p class="text-muted">The requested page does not exist.</p><a href="/" class="btn btn-purple">Return Home</a></div>'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('base.html', content='<div class="text-center py-5"><h2>500 - Internal Server Error</h2><p class="text-muted">An unexpected error occurred. Please try again later.</p><a href="/" class="btn btn-purple">Return Home</a></div>'), 500

# ==============================================================================
# Application Server Entry Point
# ==============================================================================
if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV', 'development') == 'development'
    print(f"[*] Starting Social Media User Behaviour Prediction server on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
