# Social Media User Behaviour Prediction Website

A modern, full-stack machine learning web application that analyzes social media engagement metrics and user habits to predict behavioral emotional states and digital activity tiers in real time.

Built with **Python Flask**, **MongoDB**, **Scikit-Learn**, **XGBoost**, **Probability Calibration (Platt Scaling)**, and a custom **Lavender & Purple Modern UI**.

---

## 🌟 Features Overview

- **Intelligent Behavioral Classification:** Predicts user psychological and behavioral mood states:
  - `Happiness` (High reciprocal socialization, positive engagement)
  - `Neutral` (Balanced, utility-driven digital presence)
  - `Anxiety` (Elevated screen time, passive browsing, compulsive checking)
  - `Sadness` (Withdrawn scrolling, low interaction, comparison fatigue)
  - `Boredom` (Habitual time-filler browsing, low creative engagement)
  - `Anger` (Polarized debate participation, emotional friction)
- **Calibrated Probabilities:** Evaluated with Platt Scaling (`CalibratedClassifierCV`) to ensure probability outputs reflect genuine uncertainty rather than artificial confidence spikes.
- **Activity Engagement Tiers:** Automatically scores usage volume into `Low Activity`, `Medium Activity`, or `High Activity`.
- **Actionable Digital Wellness Guidance:** Provides personalized tips for balanced social media boundaries.
- **Secure Authentication & Sessions:** User registration, login, and bcrypt-salted password hashing.
- **Interactive User Dashboard:** Tracks total predictions, average daily screen time, category breakdowns, and recent prediction previews.
- **Persistent Prediction History:** Saves user inputs, predicted outputs, and timestamps in MongoDB (`social_media_behaviour_db`).
- **One-Click Behavioral Presets:** Autofills example user profiles (Active Creator, Mindful Professional, High Screen-Time, Debater) for instant testing.
- **Modern Responsive Design:** Custom white-and-lavender aesthetic, purple gradient buttons, rounded cards, and smooth hover effects.

---

## 📊 Dataset Reference & Attribution

- **Dataset Name:** Social Media Usage and Emotional Well-Being
- **Original Author/Creator:** Julian Emirhan Bulut (Kaggle)
- **Source Link:** [Kaggle Dataset](https://www.kaggle.com/datasets/emirhanbulut/social-media-usage-and-emotional-well-being) &amp; GitHub Mirror (`MJSasikanth08/Exploratory-Data-Analysis`)
- **License:** **MIT License** (Free for educational, academic, and commercial use)
- **Dataset Size:** 200 verified unique records (purged 800 duplicate rows identified during audit) across 7 platforms.
- **Evaluated Platforms:** Instagram, Twitter/X, Facebook, LinkedIn, WhatsApp, Telegram, Snapchat.

### Feature Attributes (Input Features)
| Feature Name | Type | Description | Range / Values |
| :--- | :--- | :--- | :--- |
| `Platform` | Categorical | Primary social application | Instagram, Twitter, Facebook, LinkedIn, Whatsapp, Telegram, Snapchat |
| `Gender` | Categorical | Self-reported gender identity | Female, Male, Non-binary |
| `Age` | Numerical | Age in years | 21 &ndash; 35 |
| `Daily_Usage_Time (minutes)` | Numerical | Active daily minutes on platform | 40 &ndash; 200 min/day |
| `Posts_Per_Day` | Numerical | Number of posts created/shared | 1 &ndash; 8 posts/day |
| `Likes_Received_Per_Day` | Numerical | Average reactions received | 5 &ndash; 110 likes/day |
| `Comments_Received_Per_Day` | Numerical | Comments received | 2 &ndash; 40 comments/day |
| `Messages_Sent_Per_Day` | Numerical | Direct chats/messages sent | 8 &ndash; 50 messages/day |

### Prediction Target
- `Dominant_Emotion` / Ground-Truth Behavioral State: `Happiness` (40), `Neutral` (40), `Anxiety` (34), `Sadness` (32), `Boredom` (28), `Anger` (26).
- Zero post-event or target leakage: all inputs are strictly observable user metrics available at prediction time.

---

## 🤖 Genuine Machine Learning Model Benchmarks

Evaluated on the verified deduplicated dataset (200 records: 160 training samples, 40 held-out test samples) using 5-Fold Stratified Cross-Validation on the training partition:

| Algorithm | Train Acc | 5-Fold CV Acc | Test Acc | Macro F1 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 61.25% | 47.50% &plusmn; 11.42% | 50.00% | 43.37% | Underfitting baseline |
| **Decision Tree (depth=6)** | 76.25% | 51.88% &plusmn; 6.43% | 50.00% | 49.72% | High variance |
| **Random Forest (100 trees)** | 100.00% | 66.88% &plusmn; 5.80% | 70.00% | 69.21% | Strong baseline |
| **Gradient Boosting** | 100.00% | 68.12% &plusmn; 9.35% | 62.50% | 61.22% | Overfitting on small N |
| **XGBoost (Uncalibrated)** | 100.00% | 71.88% &plusmn; 8.15% | 75.00% | 75.23% | Highest raw test accuracy |
| **Calibrated XGBoost (Deployed)** | **100.00%** | **71.88% &plusmn; 8.15%** | **70.00%** | **69.74%** | **Best Calibrated Model (Log Loss: 1.0902)** |

### Class-Wise Test Performance (Calibrated XGBoost)
- **Anger:** Precision: 83.3% | Recall: 100.0% | F1-Score: 90.9% (5 test samples)
- **Anxiety:** Precision: 50.0% | Recall: 42.9% | F1-Score: 46.2% (7 test samples)
- **Boredom:** Precision: 71.4% | Recall: 83.3% | F1-Score: 76.9% (6 test samples)
- **Happiness:** Precision: 70.0% | Recall: 87.5% | F1-Score: 77.8% (8 test samples)
- **Neutral:** Precision: 71.4% | Recall: 62.5% | F1-Score: 66.7% (8 test samples)
- **Sadness:** Precision: 75.0% | Recall: 50.0% | F1-Score: 60.0% (6 test samples)

### Target Support & Sample Size Limitations
With 200 total records and 6 target classes:
- Training set contains ~21 to 32 samples per class.
- Held-out test set contains 5 to 8 samples per class.
- Classes with distinct feature distributions (such as Anger on Twitter or Happiness on Instagram) achieve high recall, whereas subtler distinctions (Anxiety vs. Sadness vs. Neutral) face higher variance due to dataset size.

---

## 📁 Project Folder Structure

```text
User_Behaviour_Prediction_mini/
│
├── app.py                      # Flask backend application & MongoDB integration
├── requirements.txt            # Python dependencies
├── Procfile                    # Production process definition (Render/Gunicorn)
├── render.yaml                 # Deployment configuration for Render
├── README.md                   # Complete documentation & project guide
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules
│
├── dataset/
│   ├── original_dataset.csv    # Original downloaded dataset (MIT License)
│   └── deduplicated_dataset.csv# Verified deduplicated dataset (200 records)
│
├── models/
│   ├── model.pkl               # Calibrated XGBoost classifier (Platt Scaling)
│   ├── preprocessor.pkl        # Scikit-learn ColumnTransformer
│   ├── label_encoder.pkl       # Target label encoder
│   ├── full_pipeline.pkl       # End-to-end fitted pipeline
│   ├── model_metrics.json      # Complete benchmark comparison & support metrics
│   └── feature_metadata.json   # Valid values and numerical ranges
│
├── notebooks/
│   └── data_analysis.ipynb     # Jupyter EDA notebook & benchmark inspection
│
├── training/
│   └── train_model.py          # Automated model training & calibration script
│
├── templates/
│   ├── base.html               # Shared layout, navbar, footer & lavender styles
│   ├── index.html              # Home landing page with hero & features
│   ├── about.html              # Project research, purpose & model metrics table
│   ├── register.html           # User registration form
│   ├── login.html              # Sign in form
│   ├── dashboard.html          # User metrics dashboard & distribution charts
│   ├── predict.html            # Prediction input form with preset buttons
│   ├── result.html             # Prediction results, calibrated probabilities & advice
│   ├── history.html            # User prediction logs table
│   └── contact.html            # Contact support & inquiries form
│
├── static/
│   ├── css/
│   │   └── style.css           # Custom Lavender & Modern UI styling
│   └── js/
│       └── script.js           # Form validation, autofill presets & UX logic
│
└── tests/
    └── test_app.py             # 10 automated unit and integration tests (100% passing)
```

---

## 🚀 Getting Started (Local Setup)

### Prerequisites
- Python 3.10 or 3.11 installed.
- MongoDB installed and running locally (or MongoDB Atlas URI).
- Git installed.

### Step 1: Open the Project
```bash
cd d:\User_Behaviour_Prediction_mini
```

### Step 2: Configure Environment Variables
```bash
copy .env.example .env
```
Default `.env`:
```env
SECRET_KEY=smbp_super_secret_key_2026_lavender_secure
FLASK_ENV=development
PORT=5000
MONGO_URI=mongodb://localhost:27017/social_media_behaviour_db
DB_NAME=social_media_behaviour_db
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run Training & Calibration Pipeline
```bash
python training/train_model.py
```

### Step 5: Run Automated Tests
```bash
python -m unittest tests/test_app.py
```
Expected output:
```text
..........
----------------------------------------------------------------------
Ran 10 tests in 0.652s

OK
```

### Step 6: Start Flask Web Application
```bash
python app.py
```
Visit: **`http://127.0.0.1:5000`**

---

## 🗄️ MongoDB Setup Guide

### Local MongoDB
- Ensure the Windows service `MongoDB` is running.
- Default connection URI: `mongodb://localhost:27017/social_media_behaviour_db`
- Collections maintained:
  - `users`: User profiles with bcrypt hashed passwords.
  - `predictions`: User predictions with input metrics, timestamps, and probabilities.
  - `contacts`: User support inquiries.

---

## 📜 License
This project is open-source under the **MIT License**. The underlying dataset by Julian Emirhan Bulut is shared under the MIT License.
