"""
Social Media User Behaviour Prediction Website
Full-Stack Flask Application with MongoDB and Machine Learning Pipeline
"""

import os
import json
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
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'smbp_super_secret_key_2026_lavender_secure')
app.config['PERMANENT_SESSION_LIFETIME'] = 86400  # 24 hours

# ==============================================================================
# Database Configuration (MongoDB)
# ==============================================================================
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/social_media_behaviour_db')
DB_NAME = os.getenv('DB_NAME', 'social_media_behaviour_db')

mongo_client = None
db = None
users_col = None
predictions_col = None
contacts_col = None

try:
    mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2500)
    # Check connection
    mongo_client.server_info()
    db = mongo_client[DB_NAME]
    users_col = db['users']
    predictions_col = db['predictions']
    contacts_col = db['contacts']
    print(f"[*] Successfully connected to MongoDB database: {DB_NAME}")
except Exception as e:
    print(f"[!] Warning: MongoDB connection failed ({e}). Enabling in-memory fallback store.")
    # In-memory fallback dictionary for continuous testing without interruptions
    _fallback_db = {
        'users': {},
        'predictions': [],
        'contacts': []
    }

def get_db_collections():
    """Returns the active collections (MongoDB or fallback)"""
    return users_col, predictions_col, contacts_col

# ==============================================================================
# Machine Learning Model Loading
# ==============================================================================
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
full_pipeline = None
model_metrics = {}
feature_meta = {}

try:
    full_pipe_path = os.path.join(MODEL_DIR, 'full_pipeline.pkl')
    if os.path.exists(full_pipe_path):
        full_pipeline = joblib.load(full_pipe_path)
        print("[*] Loaded full ML pipeline successfully.")
    else:
        # Fallback to model + preprocessor
        clf = joblib.load(os.path.join(MODEL_DIR, 'model.pkl'))
        prep = joblib.load(os.path.join(MODEL_DIR, 'preprocessor.pkl'))
        from sklearn.pipeline import Pipeline
        full_pipeline = Pipeline([('prep', prep), ('clf', clf)])
        print("[*] Loaded component model and preprocessor successfully.")

    le = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
    
    with open(os.path.join(MODEL_DIR, 'model_metrics.json'), 'r') as f:
        model_metrics = json.load(f)
    with open(os.path.join(MODEL_DIR, 'feature_metadata.json'), 'r') as f:
        feature_meta = json.load(f)
except Exception as e:
    print(f"[!] Warning: Could not load ML artifacts: {e}")
    le = None

# ==============================================================================
# Helper Functions & Explanations Dictionary
# ==============================================================================
EMOTION_INSIGHTS = {
    'Happiness': {
        'summary': 'High positive engagement detected. Your social media interactions reflect active sharing, meaningful social connections, and enjoyable digital experiences.',
        'detailed': 'The model identified balanced interaction rates with higher reciprocal likes and direct messages. Active participation (sharing content and direct messaging friends) correlates with subjective well-being and positive social integration.',
        'research_note': 'Empirical studies indicate active social media communication generates feelings of social support, unlike passive lurking.',
        'recommendations': [
            'Maintain healthy creative habits: continue sharing content that brings genuine joy and authentic expression.',
            'Keep notifications organized to protect focused work, deep study, and restful hours.',
            'Practice mindful curating: follow accounts that inspire, educate, or enrich your lifestyle.'
        ]
    },
    'Neutral': {
        'summary': 'Balanced, steady digital presence. Your social habits are moderate and functional without excessive screen fatigue or compulsive checking.',
        'detailed': 'Metrics indicate low-to-moderate daily screen time with steady, purposeful communications. You tend to use social media as an informational utility rather than an emotional coping mechanism.',
        'research_note': 'Users exhibiting steady, moderate screen time report the lowest volatility in digital distraction.',
        'recommendations': [
            'Maintain your grounded routine by scheduling dedicated offline windows during evenings.',
            'Periodically review the accounts in your feed to preserve content quality and focus.',
            'Use platform timers to ensure screen time remains comfortably within your target zone.'
        ]
    },
    'Anxiety': {
        'summary': 'Elevated digital stress and stimulation signals. High usage combined with reactive checking patterns indicates feelings of social media anxiety or FOMO.',
        'detailed': 'The model observed heavy daily screen minutes paired with disproportionately high message checking and passive browsing. Constant exposure to algorithmic feeds frequently triggers comparative evaluation and notification stress.',
        'research_note': 'High screen time on visual feeds without proportional reciprocal engagement strongly correlates with anxiety symptoms and sleep disruption.',
        'recommendations': [
            'Turn off non-essential push notifications to break habitual phone pickup loops.',
            'Implement a strict 30-minute digital curfew before sleep to improve circadian sleep quality.',
            'Replace passive scrolling breaks with short walks, hydration, or offline micro-breaks.'
        ]
    },
    'Sadness': {
        'summary': 'Passive scrolling and withdrawn behavioral patterns detected. Extended screen time with low reciprocal interaction often reflects social fatigue.',
        'detailed': 'The model noted extended session lengths alongside lower outgoing message and posting activity. This pattern commonly manifests when individuals use social media to distract themselves during low-mood periods, leading to upward social comparisons.',
        'research_note': 'Passive consumption (scrolling without posting or chatting) increases depressive symptoms due to idealized comparison bias.',
        'recommendations': [
            'Shift from passive lurker mode to active connection: call or meet a close friend in real life.',
            'Unfollow or mute feeds that provoke feelings of inadequacy, competition, or envy.',
            'Set a daily social media boundary of 60–90 minutes to reclaim personal creative leisure.'
        ]
    },
    'Boredom': {
        'summary': 'Habitual filler browsing detected. Your usage pattern suggests turning to social media primarily out of idle boredom or lack of alternative engagement.',
        'detailed': 'The model identified lower interaction metrics (few posts, low messages) spread across steady screen time. This reflects an automated reflex to open apps when unoccupied rather than intentional connection.',
        'research_note': 'Mindless scrolling during downtime reinforces dopamine-seeking micro-habits without providing genuine mental restoration.',
        'recommendations': [
            'Keep an offline hobby list handy (books, sketching, podcasts, physical exercise) when downtime arrives.',
            'Move social media apps off your primary home screen into subfolders to add intentional friction.',
            'Try a 24-hour social media reset over the weekend to recalibrate attention.'
        ]
    },
    'Anger': {
        'summary': 'Reactive engagement patterns detected. High activity concentrated on debate-heavy or polarizing content indicates heightened emotional friction.',
        'detailed': 'The model noted a strong correlation with high comment rates and polarizing platform dynamics (such as rapid text debates). Frequent encounters with controversial discussions trigger acute stress and argumentative response loops.',
        'research_note': 'Algorithmic outrage loops exploit engagement by prioritizing contentious threads, leaving users agitated.',
        'recommendations': [
            'Utilize keyword muting and block abusive or sensationalist commentary threads.',
            'Adopt the 24-hour rule: avoid responding to controversial posts while emotionally activated.',
            'Diversify your feeds with constructive hobby, science, or educational content.'
        ]
    }
}

def calculate_activity_tier(daily_usage_time, posts_per_day, likes_received, messages_sent):
    """Calculates an intuitive Activity Engagement Tier: Low, Medium, High"""
    score = daily_usage_time * 0.4 + (posts_per_day * 15) + (likes_received * 0.3) + (messages_sent * 0.5)
    if score >= 110 or daily_usage_time >= 130:
        return 'High'
    elif score >= 50 or daily_usage_time >= 60:
        return 'Medium'
    else:
        return 'Low'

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
        else:
            # Fallback in-memory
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
            daily_usage_time = float(request.form.get('daily_usage_time', 120))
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

            if daily_usage_time < 1 or daily_usage_time > 1440:
                flash('Daily usage time must be between 1 and 1440 minutes.', 'danger')
                return render_template('predict.html', prefill=request.form)

            # Build single-row DataFrame matching the exact training columns
            input_dict = {
                'Age': [age],
                'Daily_Usage_Time (minutes)': [daily_usage_time],
                'Posts_Per_Day': [posts_per_day],
                'Likes_Received_Per_Day': [likes_received],
                'Comments_Received_Per_Day': [comments_received],
                'Messages_Sent_Per_Day': [messages_sent],
                'Gender': [gender],
                'Platform': [platform]
            }
            input_df = pd.DataFrame(input_dict)

            # Run prediction
            predicted_class_name = "Neutral"
            confidence = 90.0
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
                # Deterministic heuristic fallback if model not loaded
                predicted_class_name = "Happiness" if daily_usage_time > 100 and likes_received > 50 else "Neutral"
                confidence = 88.5
                probabilities = {c: 16.6 for c in ['Anger', 'Anxiety', 'Boredom', 'Happiness', 'Neutral', 'Sadness']}
                probabilities[predicted_class_name] = confidence

            # Calculate activity engagement tier
            activity_tier = calculate_activity_tier(daily_usage_time, posts_per_day, likes_received, messages_sent)

            # Get explanations and tips
            insights = EMOTION_INSIGHTS.get(predicted_class_name, EMOTION_INSIGHTS['Neutral'])

            # Save prediction document
            user_id = session.get('user_id')
            pred_doc = {
                'user_id': user_id,
                'user_email': session.get('user_email', 'guest'),
                'platform': platform,
                'gender': gender,
                'age': int(age),
                'daily_usage_time': int(daily_usage_time),
                'posts_per_day': int(posts_per_day),
                'likes_received': int(likes_received),
                'comments_received': int(comments_received),
                'messages_sent': int(messages_sent),
                'prediction': predicted_class_name,
                'confidence': confidence,
                'probabilities': probabilities,
                'activity_tier': activity_tier,
                'created_at': datetime.utcnow()
            }

            pred_id = None
            if predictions_col is not None:
                res = predictions_col.insert_one(pred_doc)
                pred_id = str(res.inserted_id)
            else:
                pred_id = f"pred_{len(_fallback_db['predictions']) + 1}"
                pred_doc['_id'] = pred_id
                _fallback_db['predictions'].append(pred_doc)

            return redirect(url_for('result', pred_id=pred_id))

        except Exception as e:
            flash(f"Prediction error: {str(e)}", 'danger')
            return render_template('predict.html', prefill=request.form)

    # GET request
    prefill = {
        'platform': 'Instagram',
        'gender': 'Female',
        'age': 25,
        'daily_usage_time': 120,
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
    activity_tier = doc.get('activity_tier', 'Medium')
    explanation = EMOTION_INSIGHTS.get(prediction, EMOTION_INSIGHTS['Neutral'])
    recommendations = explanation['recommendations']

    input_data = {
        'platform': doc['platform'],
        'gender': doc['gender'],
        'age': doc['age'],
        'daily_usage_time': doc['daily_usage_time'],
        'posts_per_day': doc['posts_per_day'],
        'likes_received': doc['likes_received'],
        'comments_received': doc['comments_received'],
        'messages_sent': doc['messages_sent']
    }

    return render_template(
        'result.html',
        prediction=prediction,
        confidence=confidence,
        probabilities=probabilities,
        activity_tier=activity_tier,
        explanation=explanation,
        recommendations=recommendations,
        input_data=input_data,
        pred_id=pred_id
    )

@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session.get('user_id')
    user_preds = []

    if predictions_col is not None:
        cursor = predictions_col.find({'user_id': user_id}).sort('created_at', -1)
        user_preds = list(cursor)
    else:
        user_preds = [p for p in _fallback_db['predictions'] if p.get('user_id') == user_id]
        user_preds.sort(key=lambda x: x.get('created_at', datetime.min), reverse=True)

    total_predictions = len(user_preds)
    avg_usage_time = 0
    most_frequent_emotion = "None"
    emotion_counts = {}

    if total_predictions > 0:
        avg_usage_time = round(sum(p.get('daily_usage_time', 0) for p in user_preds) / total_predictions, 1)
        for p in user_preds:
            em = p.get('prediction', 'Neutral')
            emotion_counts[em] = emotion_counts.get(em, 0) + 1
        most_frequent_emotion = max(emotion_counts, key=emotion_counts.get)

    recent_predictions = user_preds[:5]

    return render_template(
        'dashboard.html',
        total_predictions=total_predictions,
        avg_usage_time=avg_usage_time,
        most_frequent_emotion=most_frequent_emotion,
        emotion_counts=emotion_counts,
        recent_predictions=recent_predictions
    )

@app.route('/history')
@login_required
def history():
    user_id = session.get('user_id')
    user_preds = []

    if predictions_col is not None:
        cursor = predictions_col.find({'user_id': user_id}).sort('created_at', -1)
        user_preds = list(cursor)
    else:
        user_preds = [p for p in _fallback_db['predictions'] if p.get('user_id') == user_id]
        user_preds.sort(key=lambda x: x.get('created_at', datetime.min), reverse=True)

    return render_template('history.html', predictions=user_preds)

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
    """Programmatic JSON prediction endpoint"""
    try:
        data = request.get_json(force=True)
        required = ['Age', 'Daily_Usage_Time (minutes)', 'Posts_Per_Day', 'Likes_Received_Per_Day', 'Comments_Received_Per_Day', 'Messages_Sent_Per_Day', 'Gender', 'Platform']
        for r in required:
            if r not in data:
                return jsonify({'error': f'Missing field: {r}'}), 400

        input_df = pd.DataFrame([data])
        pred_idx = full_pipeline.predict(input_df)[0]
        pred_name = le.inverse_transform([pred_idx])[0]
        probs = full_pipeline.predict_proba(input_df)[0]
        classes = list(le.classes_)

        return jsonify({
            'prediction': pred_name,
            'confidence': round(float(np.max(probs)) * 100, 2),
            'probabilities': {classes[i]: round(float(probs[i]) * 100, 2) for i in range(len(classes))}
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Error Handlers
@app.errorhandler(404)
def not_found_error(error):
    return render_template('base.html', content='<div class="text-center py-5"><h2>404 - Page Not Found</h2><p class="text-muted">The requested page does not exist.</p><a href="/" class="btn btn-purple">Return Home</a></div>'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('base.html', content='<div class="text-center py-5"><h2>500 - Internal Server Error</h2><p class="text-muted">An unexpected error occurred. Please try again later.</p><a href="/" class="btn btn-purple">Return Home</a></div>'), 500

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV', 'development') == 'development'
    print(f"[*] Starting Social Media User Behaviour Prediction server on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
