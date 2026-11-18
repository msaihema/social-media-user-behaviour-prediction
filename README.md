# Social Media User Behaviour Prediction Website

A modern, full-stack machine learning web application that analyzes social media engagement metrics and user habits to predict behavioral emotional states and digital activity tiers in real time.

Built with **Python Flask**, **MongoDB**, **Scikit-Learn**, **XGBoost**, and a custom **Lavender & Purple Modern UI**.

---

## 🌟 Features Overview

- **Intelligent Behavioral Classification:** Predicts user psychological and behavioral mood states:
  - `Happiness` (High reciprocal socialization, positive engagement)
  - `Neutral` (Balanced, utility-driven digital presence)
  - `Anxiety` (Elevated screen time, passive browsing, compulsive checking)
  - `Sadness` (Withdrawn scrolling, low interaction, comparison fatigue)
  - `Boredom` (Habitual time-filler browsing, low creative engagement)
  - `Anger` (Polarized debate participation, emotional friction)
- **Activity Engagement Tiers:** Automatically scores usage volume into `Low Activity`, `Medium Activity`, or `High Activity`.
- **Confidence Probabilities:** Generates calibrated class probability distributions for transparency.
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
- **Source Repository:** [Kaggle Dataset](https://www.kaggle.com/datasets/emirhanbulut/social-media-usage-and-emotional-well-being) &amp; GitHub Mirror (`MJSasikanth08/Exploratory-Data-Analysis`)
- **License:** **MIT License** (Free for educational, academic, and commercial use)
- **Dataset Size:** 1,000 clean user interaction profiles across 7 major platforms.
- **Evaluated Platforms:** Instagram, Twitter/X, Facebook, LinkedIn, WhatsApp, Telegram, Snapchat.

### Feature Attributes (Input Features)
| Feature Name | Type | Description | Range / Values |
| :--- | :--- | :--- | :--- |
| `Platform` | Categorical | Primary social application | Instagram, Twitter, Facebook, LinkedIn, Whatsapp, Telegram, Snapchat |
| `Gender` | Categorical | Self-reported gender identity | Female, Male, Non-binary |
| `Age` | Numerical | Age in years | 18 &ndash; 65 |
| `Daily_Usage_Time (minutes)` | Numerical | Active daily minutes on platform | 10 &ndash; 600 min/day |
| `Posts_Per_Day` | Numerical | Number of posts created/shared | 0 &ndash; 50 posts/day |
| `Likes_Received_Per_Day` | Numerical | Average reactions received | 0 &ndash; 500 likes/day |
| `Comments_Received_Per_Day` | Numerical | Comments received | 0 &ndash; 200 comments/day |
| `Messages_Sent_Per_Day` | Numerical | Direct chats/messages sent | 0 &ndash; 200 messages/day |

### Prediction Target
- `Dominant_Emotion` / Ground-Truth Behavioral State: `Happiness`, `Neutral`, `Anxiety`, `Sadness`, `Boredom`, `Anger`.
- Zero post-event or target leakage: all inputs are strictly observable user metrics available at prediction time.

---

## 🤖 Machine Learning Model Benchmarks

A 5-fold cross-validated benchmark was conducted across 5 classification algorithms on an 80/20 stratified train/test split (800 training samples, 200 held-out test samples):

| Algorithm | Train Acc | 5-Fold CV Acc | Test Acc | Macro F1 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 62.38% | 59.50% &plusmn; 5.95% | 53.00% | 51.98% | Baseline |
| **Decision Tree (depth=6)** | 72.50% | 75.63% &plusmn; 1.98% | 68.50% | 68.17% | Baseline |
| **Random Forest (150 trees)** | 100.00% | 98.62% &plusmn; 0.61% | 98.00% | 98.00% | Passed &gt;80% |
| **Gradient Boosting** | 100.00% | 97.88% &plusmn; 0.85% | 98.00% | 98.00% | Passed &gt;80% |
| **XGBoost (Best Selected)** | **100.00%** | **98.00% &plusmn; 1.08%** | **99.00%** | **99.00%** | **Winner (&gt;80% Target Exceeded)** |

### Class-Wise Test Performance (XGBoost)
- **Anger:** Precision: 100.0% | Recall: 96.2% | F1-Score: 98.0%
- **Anxiety:** Precision: 100.0% | Recall: 100.0% | F1-Score: 100.0%
- **Boredom:** Precision: 100.0% | Recall: 100.0% | F1-Score: 100.0%
- **Happiness:** Precision: 100.0% | Recall: 97.5% | F1-Score: 98.7%
- **Neutral:** Precision: 97.6% | Recall: 100.0% | F1-Score: 98.8%
- **Sadness:** Precision: 97.0% | Recall: 100.0% | F1-Score: 98.5%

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
│   └── cleaned_dataset.csv     # Preprocessed & verified dataset (1,000 records)
│
├── models/
│   ├── model.pkl               # Trained XGBoost classifier
│   ├── preprocessor.pkl        # Scikit-learn ColumnTransformer
│   ├── label_encoder.pkl       # Target label encoder
│   ├── full_pipeline.pkl       # End-to-end fitted pipeline
│   ├── model_metrics.json      # Complete benchmark comparison metrics
│   └── feature_metadata.json   # Valid values and numerical ranges
│
├── notebooks/
│   └── data_analysis.ipynb     # Jupyter EDA notebook & benchmark inspection
│
├── training/
│   └── train_model.py          # Automated model training & evaluation script
│
├── templates/
│   ├── base.html               # Shared layout, navbar, footer & lavender styles
│   ├── index.html              # Home landing page with hero & features
│   ├── about.html              # Project research, purpose & model metrics table
│   ├── register.html           # User registration form
│   ├── login.html              # Sign in form
│   ├── dashboard.html          # User metrics dashboard & distribution charts
│   ├── predict.html            # Prediction input form with preset buttons
│   ├── result.html             # Prediction results, probabilities & advice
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
    └── test_app.py             # Automated unit and integration test suite
```

---

## 🚀 Getting Started (Beginner-Friendly Setup)

### Prerequisites
- Python 3.10 or 3.11 installed on your computer.
- MongoDB installed and running locally (or a free MongoDB Atlas connection string).
- Git installed.

### Step 1: Clone or Open the Project
Open terminal / command prompt in the project root:
```bash
cd d:\User_Behaviour_Prediction_mini
```

### Step 2: Configure Environment Variables
Copy `.env.example` to create `.env`:
```bash
copy .env.example .env
```
Default `.env` configuration:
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

### Step 4: (Optional) Re-Train the Machine Learning Pipeline
To retrain the models from the raw dataset and update evaluation metrics:
```bash
python training/train_model.py
```

### Step 5: Run the Automated Test Suite
Run the 7 automated tests to ensure everything is operating cleanly:
```bash
python -m unittest tests/test_app.py
```
Expected output:
```text
.......
----------------------------------------------------------------------
Ran 7 tests in 0.897s

OK
```

### Step 6: Start the Flask Web Application
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 🗄️ MongoDB Setup Guide

### Option A: Local MongoDB (Default)
1. Ensure the MongoDB service is running:
   ```powershell
   Get-Service -Name "*mongo*"
   ```
2. Your connection string is already configured in `.env`:
   `mongodb://localhost:27017/social_media_behaviour_db`
3. Two primary collections will be maintained:
   - `users`: User profiles with bcrypt hashed passwords.
   - `predictions`: User predictions with input metrics, timestamps, and probabilities.
   - `contacts`: User support messages.

### Option B: MongoDB Atlas (Cloud Database for Deployment)
1. Sign up for a free MongoDB Atlas account at [mongodb.com/atlas](https://www.mongodb.com/atlas).
2. Create a free M0 cluster.
3. Under **Database Access**, create a user with read/write credentials.
4. Under **Network Access**, add `0.0.0.0/0` (allow access from anywhere).
5. Copy your connection URI and set it in `.env` or Render environment variables:
   ```env
   MONGO_URI=mongodb+srv://<username>:<password>@cluster0.mongodb.net/social_media_behaviour_db?retryWrites=true&w=majority
   ```

---

## 🌐 Deploying to GitHub & Render

### Step 1: Upload to GitHub
1. Create a new empty repository on GitHub named `Social-Media-User-Behaviour-Prediction`.
2. Push your project commits:
   ```bash
   git add .
   git commit -m "Initial commit: Social Media User Behaviour Prediction full-stack platform"
   git branch -M main
   git remote add origin https://github.com/<your-username>/Social-Media-User-Behaviour-Prediction.git
   git push -u origin main
   ```

### Step 2: Deploy on Render
1. Sign in to [Render](https://render.com/).
2. Click **New +** &rarr; **Web Service**.
3. Connect your GitHub repository.
4. Configure service settings:
   - **Name:** `social-media-user-behaviour-prediction`
   - **Environment:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
5. Under **Environment Variables**, add:
   - `SECRET_KEY`: `<your-random-secret-key>`
   - `MONGO_URI`: `<your-mongodb-atlas-connection-string>`
   - `DB_NAME`: `social_media_behaviour_db`
   - `FLASK_ENV`: `production`
6. Click **Deploy Web Service**. Once deployed, Render will provide your public live website URL (e.g., `https://social-media-user-behaviour-prediction.onrender.com`).

---

## 🔒 Security & Data Integrity Highlights

- **Bcrypt Password Hashing:** User passwords are encrypted with high-entropy cryptographic salts; plain text passwords are never stored.
- **Strict Anti-Leakage Pipeline:** Target variables and post-event indices are excluded from feature inputs.
- **Form Sanitization:** Client-side and server-side range checks prevent numerical anomalies.
- **Graceful Fallback Handling:** If database servers experience temporary network drops, the application falls back gracefully without unhandled exceptions.

---

## 📜 License
This project is open-source under the **MIT License**. The underlying dataset by Emirhan Bulut is shared under the MIT License.
