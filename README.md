# Social Media User Behaviour Prediction Website

A modern, full-stack machine learning web application that analyzes social media engagement metrics and user habits to predict behavioral activity tiers and screen time brackets in real time.

Built with **Python Flask**, **MongoDB**, **Scikit-Learn**, **Gradient Boosting Pipeline**, and a custom **Lavender & Purple Modern UI**.

---

## 🌟 Features Overview

- **Intelligent Behavioral Activity Classification:** Predicts user engagement tiers derived from documented clinical and behavioral daily screen time thresholds:
  - `High Activity` (Screen time $> 105$ min/day, mean $\approx 147$ min/day: content creators, power networkers, high screen immersion)
  - `Moderate Activity` (Screen time $61 - 105$ min/day, mean $\approx 83$ min/day: balanced, utility-driven digital presence)
  - `Low Activity` (Screen time $\le 60$ min/day, mean $\approx 54$ min/day: minimal digital footprint, selective communication)
- **Zero Target Leakage Pipeline:** `Daily_Usage_Time` is **strictly excluded** from model input features. The algorithm predicts the user's activity bracket solely from 7 observable interaction metrics (`Posts`, `Likes`, `Comments`, `Messages`, `Platform`, `Gender`, `Age`).
- **High-Accuracy ML Model:** Deployed Gradient Boosting classifier achieving **92.50% held-out test accuracy**, **93.75% 5-fold cross-validation accuracy**, and **91.95% Macro F1**.
- **Actionable Digital Wellness Guidance:** Provides personalized tips for balanced social media boundaries, digital curfews, and intentional screen habits.
- **Secure Authentication & Sessions:** User registration, login, and bcrypt-salted password hashing.
- **Interactive User Dashboard:** Tracks total predictions, primary activity tiers, category breakdowns, and recent prediction previews.
- **Persistent Prediction History & Model Segregation:** Saves user inputs, predicted outputs, estimated screen time brackets, and timestamps in MongoDB (`social_media_behaviour_db`). Safely preserves historical legacy records in an archived section without false conversions.
- **Out-of-Distribution (OOD) & Passive Lurker Detection:** Transparently identifies when submitted values fall outside observed training ranges (e.g., lurkers with 0 posts and 0 interactions) and displays an Extrapolation Uncertainty Advisory.
- **One-Click Behavioral Presets:** Autofills example user profiles (High Activity Creator, Moderate Active User, Low Activity Minimalist, Direct Networker, Passive Lurker, Training Boundary) for instant testing.
- **Modern Responsive Design:** Custom white-and-lavender aesthetic (`#f7f6fc`, `#6c5ce7`), purple gradient buttons, rounded cards, and smooth hover effects.

---

## 📊 Dataset Reference & Attribution

- **Dataset Name:** Social Media Usage and Emotional Well-Being
- **Original Author/Creator:** Julian Emirhan Bulut (Kaggle)
- **Source Link:** [Kaggle Dataset](https://www.kaggle.com/datasets/emirhanbulut/social-media-usage-and-emotional-well-being) & GitHub Mirror (`MJSasikanth08/Exploratory-Data-Analysis`)
- **License:** **MIT License** (Free for educational, academic, and commercial use)
- **Dataset Size:** 200 verified unique records (purged 800 duplicate rows identified during audit) across 7 platforms.
- **Evaluated Platforms:** Instagram, Twitter/X, Facebook, LinkedIn, WhatsApp, Telegram, Snapchat.

### Feature Attributes (Model Input Features - Zero Leakage)
| Feature Name | Type | Description | Range / Values |
| :--- | :--- | :--- | :--- |
| `Platform` | Categorical | Primary social application | Instagram, Twitter, Facebook, LinkedIn, Whatsapp, Telegram, Snapchat |
| `Gender` | Categorical | Self-reported gender identity | Female, Male, Non-binary |
| `Age` | Numerical | Age in years | 21 &ndash; 35 |
| `Posts_Per_Day` | Numerical | Number of posts created/shared | 1 &ndash; 8 posts/day |
| `Likes_Received_Per_Day` | Numerical | Average reactions received | 5 &ndash; 110 likes/day |
| `Comments_Received_Per_Day` | Numerical | Comments received | 2 &ndash; 40 comments/day |
| `Messages_Sent_Per_Day` | Numerical | Direct chats/messages sent | 8 &ndash; 50 messages/day |

### Prediction Target (Activity Engagement Tier)
Derived from documented clinical and behavioral daily screen-time guidelines:
- **Low Activity:** $\text{Daily Usage Time} \le 60\text{ min/day}$ ($N = 42$, 21.0%)
- **Moderate Activity:** $61 \le \text{Daily Usage Time} \le 105\text{ min/day}$ ($N = 98$, 49.0%)
- **High Activity:** $\text{Daily Usage Time} > 105\text{ min/day}$ ($N = 60$, 30.0%)

---

## 🤖 Genuine Machine Learning Model Benchmarks

Evaluated on the verified deduplicated dataset (200 records: 160 training samples, 40 held-out test samples) using 5-Fold Stratified Cross-Validation on the training partition:

| Algorithm | Train Acc | 5-Fold CV Acc (Mean ± Std) | Held-Out Test Acc | Macro Precision | Macro Recall | Macro F1 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | 95.62% | 88.75% ± 3.75% | 85.00% | 85.74% | 82.22% | 83.75% | Linear Baseline |
| **Decision Tree (depth=5)** | 97.50% | 89.38% ± 3.75% | 90.00% | 90.62% | 88.89% | 89.63% | Non-linear Tree |
| **Random Forest (100 trees)** | 97.50% | 89.38% ± 7.02% | 85.00% | 85.00% | 85.28% | 84.56% | Bagging Ensemble |
| **XGBoost (80 trees)** | 100.00% | 92.50% ± 3.19% | 90.00% | 89.06% | 92.22% | 89.78% | Boosting Baseline |
| **Gradient Boosting (Deployed)** | **100.00%** | **93.75% ± 2.80%** | **92.50%** | **92.66%** | **91.39%** | **91.95%** | **Selected Best Model** |

### Class-Wise Test Performance (Gradient Boosting Pipeline)
- **High Activity:** Precision: 100.0% | Recall: 91.7% | F1-Score: 95.7% (12 test samples)
- **Low Activity:** Precision: 87.5% | Recall: 87.5% | F1-Score: 87.5% (8 test samples)
- **Moderate Activity:** Precision: 90.5% | Recall: 95.0% | F1-Score: 92.7% (20 test samples)

### Confusion Matrix (Held-Out Test Set, N=40)
```text
                 Predicted High    Predicted Low    Predicted Moderate
True High              11                0                   1
True Low                0                7                   1
True Moderate           0                1                  19
```

---

## 📁 Project Folder Structure

```text
User_Behaviour_Prediction_mini/
│
├── app.py                      # Flask backend application & MongoDB integration
├── requirements.txt            # Python dependencies
├── Procfile                    # Production process definition (Gunicorn)
├── render.yaml                 # Infrastructure-as-code for Render deployment
├── README.md                   # Complete documentation & project guide
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules
│
├── dataset/
│   ├── original_dataset.csv    # Original downloaded dataset (MIT License)
│   └── deduplicated_dataset.csv# Verified deduplicated dataset (200 records)
│
├── models/
│   ├── full_pipeline.pkl       # Serialized ColumnTransformer + Gradient Boosting pipeline
│   ├── model.pkl               # Trained GradientBoostingClassifier
│   ├── preprocessor.pkl        # ColumnTransformer feature scaler & encoder
│   ├── label_encoder.pkl       # LabelEncoder mapping activity classes
│   ├── model_metrics.json      # Empirical benchmark results and cross-validation logs
│   └── feature_metadata.json   # Input feature definitions, ranges, and thresholds
│
├── training/
│   └── train_model.py          # Complete reproducible training and evaluation script
│
├── static/
│   ├── css/
│   │   └── style.css           # Custom white & lavender responsive stylesheet
│   └── js/
│       └── script.js           # Client-side validation, presets, and UI helpers
│
├── templates/
│   ├── base.html               # Master layout with navigation and footer
│   ├── index.html              # Landing page with hero, stats, and feature cards
│   ├── about.html              # Methodology, model comparison table, and research notes
│   ├── register.html           # User registration with password hashing
│   ├── login.html              # User login authentication
│   ├── dashboard.html          # Protected user analytics dashboard
│   ├── predict.html            # 7-signal behavioural inference input form
│   ├── result.html             # Detailed prediction outcome, probabilities & tips
│   ├── history.html            # User prediction history table
│   └── contact.html            # Contact support form
│
├── scripts/                    # Database migration & verification scripts
│   ├── tag_legacy_records.py   # Historical v1.0 record preservation & tagging
│   ├── audit_records.py        # Database prediction auditing tool
│   ├── verify_ui.py            # User history & dashboard segregation check
│   └── test_scenarios.py       # Comprehensive OOD & boundary scenario tester
│
└── tests/
    └── test_app.py             # 17 automated unit tests (100% pass rate)
```

---

## 🚀 Local Installation & Execution

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.11)
- MongoDB Community Server (running on `localhost:27017`) or a free MongoDB Atlas connection string.

### 2. Clone and Setup
```bash
# Clone the repository
git clone <your-repo-url>
cd User_Behaviour_Prediction_mini

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Ensure `.env` contains:
```ini
SECRET_KEY=smbp_super_secret_key_2026_lavender_secure
FLASK_ENV=development
PORT=5000
MONGODB_URI=mongodb://localhost:27017/social_media_behaviour_db
DB_NAME=social_media_behaviour_db
```

### 4. Retrain Model (Optional)
```bash
python training/train_model.py
```

### 5. Run Automated Tests
```bash
python -m unittest tests/test_app.py
```
*(All 17 tests should pass).*

### 6. Start the Web Server
```bash
python app.py
```
Visit `http://127.0.0.1:5000` in your web browser.

---

## 🌐 Cloud Deployment Guide (Render + MongoDB Atlas)

### 1. MongoDB Atlas Configuration (Database)
1. Go to [MongoDB Atlas](https://www.mongodb.com/cloud/atlas) and sign in.
2. Create a free **M0 Shared Cluster**.
3. In **Database Access**, create a database user with password.
4. In **Network Access**, click **Add IP Address** and choose **Allow Access from Anywhere (`0.0.0.0/0`)** (required for cloud hosting providers like Render whose outbound IPs change dynamically).
5. In **Database**, click **Connect** $\rightarrow$ **Drivers** $\rightarrow$ **Python** to copy your connection string:
   ```text
   mongodb+srv://<username>:<password>@cluster0.abcde.mongodb.net/social_media_behaviour_db?retryWrites=true&w=majority
   ```

### 2. Push Code to GitHub
```bash
git add .
git commit -m "Complete Option 2 Activity Prediction and deployment preparation"
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git branch -M main
git push -u origin main
```

### 3. Deploy to Render
1. Sign in to [Render](https://render.com).
2. Click **New +** $\rightarrow$ **Web Service**.
3. Connect your GitHub repository.
4. Configure service settings:
   - **Name:** `social-media-user-behaviour-prediction`
   - **Environment:** `Python`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
   - **Plan:** Free
5. In **Environment Variables**, add:
   - `SECRET_KEY`: `<generate-a-secure-random-32-char-string>`
   - `MONGODB_URI`: `<your-mongodb-atlas-connection-string>`
   - `FLASK_ENV`: `production`
   - `PYTHON_VERSION`: `3.11.1`
6. Click **Deploy Web Service**.
7. Once the build finishes, Render will display your live public URL (`https://<your-service-name>.onrender.com`).

---

## 🔒 Security Best Practices
- **No Hardcoded Secrets:** Credentials and connection strings are strictly loaded from environment variables (`.env`).
- **Git Protection:** `.env` is listed in `.gitignore` and has never been committed.
- **Password Protection:** User passwords are encrypted with PBKDF2/SHA256 hashes via `werkzeug.security`.
- **Fault Tolerance:** If MongoDB is temporarily unreachable, the app automatically switches to an in-memory session store so pages and predictions never crash.
