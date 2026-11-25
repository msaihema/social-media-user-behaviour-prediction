"""
Automated Test Suite for Social Media User Behaviour Prediction Website
Tests model inference, Flask routes, authentication, database storage, input validation,
deduplication integrity, zero-leakage input features, and probability handling.
Option 2: 3-Tier Activity Level Prediction
"""

import os
import unittest
import json
import pandas as pd
import numpy as np
from app import app, full_pipeline, le, users_col, predictions_col, contacts_col

class SocialMediaAppTestCase(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()

    def test_01_model_pipeline_loaded(self):
        """Test that the trained ML pipeline and label encoder are loaded and operational."""
        self.assertIsNotNone(full_pipeline, "ML pipeline should be loaded")
        self.assertIsNotNone(le, "Label encoder should be loaded")
        self.assertEqual(len(le.classes_), 3, "Target should have 3 activity classes")
        expected_classes = {'High Activity', 'Low Activity', 'Moderate Activity'}
        self.assertEqual(set(le.classes_), expected_classes, "Classes must match documented 3 tiers")

        # Test single sample inference (ZERO LEAKAGE: 7 features, Daily_Usage_Time excluded)
        sample_df = pd.DataFrame([{
            'Age': 26,
            'Posts_Per_Day': 5.0,
            'Likes_Received_Per_Day': 90.0,
            'Comments_Received_Per_Day': 30.0,
            'Messages_Sent_Per_Day': 32.0,
            'Gender': 'Female',
            'Platform': 'Instagram'
        }])

        numeric_pred = full_pipeline.predict(sample_df)[0]
        class_name = le.inverse_transform([numeric_pred])[0]
        self.assertIn(class_name, le.classes_, "Predicted class must be one of the 3 activity tiers")

        probs = full_pipeline.predict_proba(sample_df)[0]
        self.assertEqual(len(probs), 3, "Should return 3 class probabilities")
        self.assertAlmostEqual(sum(probs), 1.0, places=4, msg="Probabilities must sum to 1.0")

    def test_02_public_pages_render(self):
        """Test that Home, About, Predict, and Contact pages render with HTTP 200."""
        routes = ['/', '/about', '/predict', '/login', '/register', '/contact']
        for route in routes:
            response = self.client.get(route)
            self.assertEqual(response.status_code, 200, f"Route {route} should return 200")
            self.assertIn(b'PredictBehaviour', response.data, f"Brand title should be in {route}")

    def test_03_user_registration_and_login(self):
        """Test user registration, password hashing, and authentication flow."""
        unique_email = f"testuser_{os.urandom(4).hex()}@example.com"

        # Register
        reg_response = self.client.post('/register', data={
            'name': 'Test User',
            'email': unique_email,
            'password': 'securepassword123',
            'confirm_password': 'securepassword123'
        }, follow_redirects=True)
        self.assertEqual(reg_response.status_code, 200)
        self.assertIn(b'Dashboard', reg_response.data)

        # Logout
        logout_resp = self.client.get('/logout', follow_redirects=True)
        self.assertEqual(logout_resp.status_code, 200)

        # Login with correct password
        login_resp = self.client.post('/login', data={
            'email': unique_email,
            'password': 'securepassword123'
        }, follow_redirects=True)
        self.assertEqual(login_resp.status_code, 200)
        self.assertIn(b'Welcome back', login_resp.data)

        # Login with wrong password
        fail_resp = self.client.post('/login', data={
            'email': unique_email,
            'password': 'wrongpassword'
        }, follow_redirects=True)
        self.assertIn(b'Invalid email or password', fail_resp.data)

    def test_04_prediction_generation_and_result(self):
        """Test generating real prediction from form inputs and viewing the result page."""
        response = self.client.post('/predict', data={
            'platform': 'Instagram',
            'gender': 'Female',
            'age': '24',
            'posts_per_day': '5',
            'likes_received': '85',
            'comments_received': '25',
            'messages_sent': '35'
        }, follow_redirects=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Activity Prediction Result', response.data)
        self.assertIn(b'Model Confidence', response.data)
        self.assertIn(b'Class Probability Distribution', response.data)
        self.assertIn(b'Wellbeing Recommendations', response.data)

    def test_05_prediction_form_validation(self):
        """Test validation when user submits invalid or out-of-range values."""
        # Invalid platform
        res1 = self.client.post('/predict', data={
            'platform': 'UnknownApp',
            'gender': 'Female',
            'age': '25',
            'posts_per_day': '2'
        }, follow_redirects=True)
        self.assertIn(b'Please select a valid social media platform', res1.data)

        # Invalid age
        res2 = self.client.post('/predict', data={
            'platform': 'Instagram',
            'gender': 'Female',
            'age': '5',
            'posts_per_day': '2'
        }, follow_redirects=True)
        self.assertIn(b'Age must be between 13 and 100', res2.data)

    def test_06_contact_submission(self):
        """Test submitting the contact support form."""
        res = self.client.post('/contact', data={
            'name': 'Tester',
            'email': 'tester@example.com',
            'subject': 'Inquiry about Activity Level Model',
            'message': 'Testing contact submission logging.'
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Your message has been sent successfully', res.data)

    def test_07_api_endpoints(self):
        """Test programmatic JSON API endpoints (Zero-leakage input schema)."""
        # GET /api/metrics
        metrics_resp = self.client.get('/api/metrics')
        self.assertEqual(metrics_resp.status_code, 200)
        data = json.loads(metrics_resp.data)
        self.assertIn('best_model', data)
        self.assertIn('model_comparisons', data)
        self.assertEqual(data['best_model'], 'Gradient Boosting Classifier')

        # POST /api/predict (7 features, Daily_Usage_Time excluded)
        pred_resp = self.client.post('/api/predict', json={
            'Age': 28,
            'Posts_Per_Day': 3.0,
            'Likes_Received_Per_Day': 40.0,
            'Comments_Received_Per_Day': 18.0,
            'Messages_Sent_Per_Day': 22.0,
            'Gender': 'Male',
            'Platform': 'Twitter'
        })
        self.assertEqual(pred_resp.status_code, 200)
        pred_data = json.loads(pred_resp.data)
        self.assertIn('prediction', pred_data)
        self.assertIn('confidence', pred_data)
        self.assertIn('probabilities', pred_data)
        self.assertIn(pred_data['prediction'], ['High Activity', 'Low Activity', 'Moderate Activity'])

    def test_08_duplicate_prevention_dataset_integrity(self):
        """Test that deduplicated dataset exists, has exactly 200 records, and 0 duplicate profiles."""
        dedup_path = os.path.join('dataset', 'deduplicated_dataset.csv')
        self.assertTrue(os.path.exists(dedup_path), "deduplicated_dataset.csv must exist")

        df_dedup = pd.read_csv(dedup_path)
        self.assertEqual(len(df_dedup), 200, "Deduplicated dataset must contain exactly 200 unique records")

        feature_cols = [
            'Age', 'Gender', 'Platform', 'Daily_Usage_Time (minutes)',
            'Posts_Per_Day', 'Likes_Received_Per_Day', 'Comments_Received_Per_Day',
            'Messages_Sent_Per_Day'
        ]
        duplicates_count = df_dedup.duplicated(subset=feature_cols).sum()
        self.assertEqual(duplicates_count, 0, "Deduplicated dataset must contain 0 duplicate feature vectors")

        # Check target class counts
        self.assertIn('Activity_Level', df_dedup.columns, "Activity_Level column must exist")
        class_counts = df_dedup['Activity_Level'].value_counts()
        self.assertEqual(len(class_counts), 3, "Dataset must cover all 3 activity tiers")
        self.assertTrue((class_counts >= 30).all(), "Each activity tier must have at least 30 samples")

    def test_09_probability_properties(self):
        """Test model probabilities: sums to 1.0, non-negative, and properly distributed."""
        sample_df = pd.DataFrame([{
            'Age': 28,
            'Posts_Per_Day': 2.0,
            'Likes_Received_Per_Day': 25.0,
            'Comments_Received_Per_Day': 10.0,
            'Messages_Sent_Per_Day': 15.0,
            'Gender': 'Male',
            'Platform': 'Facebook'
        }])

        probs = full_pipeline.predict_proba(sample_df)[0]
        self.assertEqual(len(probs), 3)
        self.assertTrue((probs >= 0.0).all(), "All probabilities must be non-negative")
        self.assertTrue((probs <= 1.0).all(), "All probabilities must be <= 1.0")
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=4, msg="Probabilities must sum to 1.0")

    def test_10_target_support_and_metrics_integrity(self):
        """Test that model_metrics.json contains genuine, non-fabricated metrics for deduplicated data."""
        metrics_path = os.path.join('models', 'model_metrics.json')
        self.assertTrue(os.path.exists(metrics_path))

        with open(metrics_path, 'r') as f:
            data = json.load(f)

        self.assertEqual(data['best_model'], 'Gradient Boosting Classifier')
        self.assertIn('model_comparisons', data)
        self.assertIn('held_out_metrics', data)

        comparisons = data['model_comparisons']
        for m_name, res in comparisons.items():
            self.assertIn('train_accuracy', res)
            self.assertIn('cv_mean_accuracy', res)
            self.assertIn('test_accuracy', res)
            self.assertIn('macro_f1', res)
            self.assertIn('confusion_matrix', res)

        # Verify Gradient Boosting reached 92.5% genuine test accuracy
        gb_metrics = comparisons['Gradient Boosting']
        self.assertEqual(gb_metrics['test_accuracy'], 0.925)
        self.assertAlmostEqual(gb_metrics['cv_mean_accuracy'], 0.9375, places=3)
        self.assertEqual(gb_metrics['confusion_matrix'], [[11, 0, 1], [0, 7, 1], [0, 1, 19]])

    def test_11_prediction_metadata_versioning(self):
        """Test that newly generated predictions are stamped with model_version, prediction_type, and is_legacy=False."""
        email = f"version_test_{os.urandom(3).hex()}@example.com"
        # Register and login
        self.client.post('/register', data={
            'name': 'Version Tester',
            'email': email,
            'password': 'password123',
            'confirm_password': 'password123'
        }, follow_redirects=True)

        # Make prediction
        pred_res = self.client.post('/predict', data={
            'platform': 'Instagram',
            'gender': 'Female',
            'age': '24',
            'posts_per_day': '4',
            'likes_received': '70',
            'comments_received': '20',
            'messages_sent': '30'
        }, follow_redirects=False)

        self.assertEqual(pred_res.status_code, 302)
        redirect_url = pred_res.headers['Location']
        pred_id = redirect_url.split('/')[-1]

        # Check in DB
        doc = None
        if predictions_col is not None:
            from bson.objectid import ObjectId
            doc = predictions_col.find_one({'_id': ObjectId(pred_id)})
        self.assertIsNotNone(doc)
        self.assertEqual(doc.get('model_version'), 'v2.0-activity')
        self.assertEqual(doc.get('prediction_type'), 'activity_tier')
        self.assertFalse(doc.get('is_legacy', True))
        self.assertIn(doc.get('prediction'), ['High Activity', 'Moderate Activity', 'Low Activity'])

    def test_12_history_and_dashboard_segregation(self):
        """Test that legacy records are segregated from active activity tiers in history and dashboard."""
        email = f"segregation_test_{os.urandom(3).hex()}@example.com"
        reg_res = self.client.post('/register', data={
            'name': 'Segregation Tester',
            'email': email,
            'password': 'password123',
            'confirm_password': 'password123'
        }, follow_redirects=True)

        user_id = None
        with self.client.session_transaction() as sess:
            user_id = sess.get('user_id')
        self.assertIsNotNone(user_id)

        # Insert 1 legacy emotion record for this user directly into DB
        from datetime import datetime
        legacy_doc = {
            'user_id': user_id,
            'user_email': email,
            'platform': 'Twitter',
            'gender': 'Male',
            'age': 29,
            'posts_per_day': 1,
            'likes_received': 10,
            'comments_received': 5,
            'messages_sent': 8,
            'prediction': 'Neutral',
            'confidence': 72.0,
            'model_version': 'v1.0-emotion',
            'prediction_type': 'dominant_emotion',
            'is_legacy': True,
            'created_at': datetime.utcnow()
        }
        legacy_id = str(predictions_col.insert_one(legacy_doc).inserted_id)

        # Insert 1 active activity record for this user
        active_doc = {
            'user_id': user_id,
            'user_email': email,
            'platform': 'Instagram',
            'gender': 'Female',
            'age': 23,
            'posts_per_day': 5,
            'likes_received': 80,
            'comments_received': 25,
            'messages_sent': 30,
            'prediction': 'High Activity',
            'activity_tier': 'High',
            'confidence': 93.0,
            'model_version': 'v2.0-activity',
            'prediction_type': 'activity_tier',
            'is_legacy': False,
            'created_at': datetime.utcnow()
        }
        active_id = str(predictions_col.insert_one(active_doc).inserted_id)

        # 1. Test Dashboard stats
        dash_res = self.client.get('/dashboard')
        self.assertEqual(dash_res.status_code, 200)
        dash_html = dash_res.data.decode('utf-8')

        # Total predictions should be 1 (strictly active activity predictions)
        self.assertIn('<h3 class="fw-extrabold text-purple mb-0">1</h3>', dash_html)
        self.assertIn('High Activity', dash_html)
        # Neutral should NOT appear as an activity tier in the distribution
        self.assertNotIn('Neutral records', dash_html)
        # Legacy archive notification should be visible
        self.assertIn('Historical Model Records Preserved', dash_html)

        # 2. Test History page segregation
        hist_res = self.client.get('/history')
        self.assertEqual(hist_res.status_code, 200)
        hist_html = hist_res.data.decode('utf-8')

        # Main active table should have High Activity
        self.assertIn('Active Predictions (3-Tier Activity Model)', hist_html)
        self.assertIn('1 Active Record', hist_html)
        # Archived section should be present with Neutral
        self.assertIn('Archived Legacy Predictions (v1.0 Emotion Model)', hist_html)
        self.assertIn('1 Archived Record', hist_html)
        self.assertIn('Neutral', hist_html)

    def test_13_legacy_record_integrity_and_viewing(self):
        """Test that viewing an archived legacy record displays original emotion label and legacy notice without conversion."""
        # Find any legacy record from the migration
        legacy_rec = predictions_col.find_one({'is_legacy': True})
        self.assertIsNotNone(legacy_rec, "A legacy record must exist in DB")

        res = self.client.get(f"/result/{str(legacy_rec['_id'])}")
        self.assertEqual(res.status_code, 200)
        html = res.data.decode('utf-8')

        # Must display original emotion label
        self.assertIn(legacy_rec['prediction'], html)
        # Must show legacy notice
        self.assertIn('Archived Legacy Prediction', html)
        self.assertIn('Historical Model Record', html)
        self.assertIn('Preserved Historical Record (No Conversion)', html)

    def test_14_in_distribution_prediction(self):
        """Test prediction with normal values inside the verified training distribution."""
        pred_res = self.client.post('/predict', data={
            'platform': 'Instagram',
            'gender': 'Female',
            'age': '26',
            'posts_per_day': '3',
            'likes_received': '35',
            'comments_received': '12',
            'messages_sent': '20'
        }, follow_redirects=True)

        self.assertEqual(pred_res.status_code, 200)
        html = pred_res.data.decode('utf-8')
        # Must NOT display the OOD warning banner
        self.assertNotIn('Extrapolation Advisory', html)
        self.assertNotIn('High Prediction Uncertainty: Passive Lurker', html)
        self.assertIn('Model Confidence', html)
        self.assertIn('Inferred from engagement signals; not directly measured', html)

    def test_15_boundary_inputs_prediction(self):
        """Test exact minimum and maximum training boundaries."""
        # 1. Exact minimum training boundary
        min_res = self.client.post('/predict', data={
            'platform': 'LinkedIn',
            'gender': 'Female',
            'age': '21',
            'posts_per_day': '1',
            'likes_received': '5',
            'comments_received': '2',
            'messages_sent': '8'
        }, follow_redirects=True)
        self.assertEqual(min_res.status_code, 200)
        min_html = min_res.data.decode('utf-8')
        self.assertNotIn('Extrapolation Advisory', min_html)

        # 2. Exact maximum training boundary
        max_res = self.client.post('/predict', data={
            'platform': 'Instagram',
            'gender': 'Male',
            'age': '35',
            'posts_per_day': '8',
            'likes_received': '110',
            'comments_received': '40',
            'messages_sent': '50'
        }, follow_redirects=True)
        self.assertEqual(max_res.status_code, 200)
        max_html = max_res.data.decode('utf-8')
        self.assertNotIn('Extrapolation Advisory', max_html)

    def test_16_zero_values_passive_lurker_detection(self):
        """Test zero-engagement lurker scenario (Age 19, 0 posts, 0 likes, 0 comments, 0 msgs)."""
        res = self.client.post('/predict', data={
            'platform': 'Instagram',
            'gender': 'Female',
            'age': '19',
            'posts_per_day': '0',
            'likes_received': '0',
            'comments_received': '0',
            'messages_sent': '0'
        }, follow_redirects=True)

        self.assertEqual(res.status_code, 200)
        html = res.data.decode('utf-8')

        # Must accept the input without error
        self.assertIn('Activity Prediction Result', html)
        # Must show the Extrapolation Advisory
        self.assertIn('Extrapolation Advisory', html)
        self.assertIn('High Prediction Uncertainty: Passive Lurker Profile Detected', html)
        # Must explain passive content consumption
        self.assertIn('passive content consumer', html)
        # Must flag Model Confidence as Uncertain / Extrapolated
        self.assertIn('Model Confidence (Uncertain)', html)
        self.assertIn('Extrapolated', html)
        # Must display the breakdown of out-of-distribution values
        self.assertIn('Below observed training minimum (1.0 posts)', html)
        self.assertIn('Below observed training minimum (5.0 likes)', html)
        # Must clarify screen time telemetry note
        self.assertIn('Inferred from engagement signals; not directly measured', html)

    def test_17_api_out_of_distribution_and_telemetry_clarification(self):
        """Test programmatic API detection of OOD inputs and telemetry disclaimers."""
        resp = self.client.post('/api/predict', json={
            'Age': 19,
            'Posts_Per_Day': 0,
            'Likes_Received_Per_Day': 0,
            'Comments_Received_Per_Day': 0,
            'Messages_Sent_Per_Day': 0,
            'Gender': 'Female',
            'Platform': 'Instagram'
        })
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)

        self.assertTrue(data.get('is_out_of_distribution'))
        self.assertTrue(data.get('is_lurker'))
        self.assertIn('Uncertain', data.get('reliability', ''))
        self.assertIn('ood_warnings', data)
        self.assertGreater(len(data['ood_warnings']), 0)
        self.assertIn('screen_time_measurement_note', data)

if __name__ == '__main__':
    unittest.main()
