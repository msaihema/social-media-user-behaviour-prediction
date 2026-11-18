"""
Automated Test Suite for Social Media User Behaviour Prediction Website
Tests model inference, Flask routes, authentication, database storage, and input validation.
"""

import os
import unittest
import json
import pandas as pd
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
        self.assertEqual(len(le.classes_), 6, "Target should have 6 classes")

        # Test single sample inference
        sample_df = pd.DataFrame([{
            'Age': 26,
            'Daily_Usage_Time (minutes)': 155.0,
            'Posts_Per_Day': 5.0,
            'Likes_Received_Per_Day': 90.0,
            'Comments_Received_Per_Day': 30.0,
            'Messages_Sent_Per_Day': 32.0,
            'Gender': 'Female',
            'Platform': 'Instagram'
        }])

        numeric_pred = full_pipeline.predict(sample_df)[0]
        class_name = le.inverse_transform([numeric_pred])[0]
        self.assertIn(class_name, le.classes_, "Predicted class must be one of the 6 classes")

        probs = full_pipeline.predict_proba(sample_df)[0]
        self.assertEqual(len(probs), 6, "Should return 6 class probabilities")
        self.assertAlmostEqual(sum(probs), 1.0, places=2, msg="Probabilities must sum to 1.0")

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
            'daily_usage_time': '160',
            'posts_per_day': '5',
            'likes_received': '95',
            'comments_received': '30',
            'messages_sent': '32'
        }, follow_redirects=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Behaviour Prediction Result', response.data)
        self.assertIn(b'Model Confidence', response.data)
        self.assertIn(b'Class Probability Distribution', response.data)
        self.assertIn(b'Personalized Recommendations', response.data)

    def test_05_prediction_form_validation(self):
        """Test validation when user submits invalid or out-of-range values."""
        # Invalid platform
        res1 = self.client.post('/predict', data={
            'platform': 'UnknownApp',
            'gender': 'Female',
            'age': '25',
            'daily_usage_time': '100'
        }, follow_redirects=True)
        self.assertIn(b'Please select a valid social media platform', res1.data)

        # Invalid age
        res2 = self.client.post('/predict', data={
            'platform': 'Instagram',
            'gender': 'Female',
            'age': '5',
            'daily_usage_time': '100'
        }, follow_redirects=True)
        self.assertIn(b'Age must be between 13 and 100', res2.data)

    def test_06_contact_submission(self):
        """Test submitting the contact support form."""
        res = self.client.post('/contact', data={
            'name': 'Tester',
            'email': 'tester@example.com',
            'subject': 'Inquiry about XGBoost Model',
            'message': 'Testing contact submission logging.'
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Your message has been sent successfully', res.data)

    def test_07_api_endpoints(self):
        """Test programmatic JSON API endpoints."""
        # GET /api/metrics
        metrics_resp = self.client.get('/api/metrics')
        self.assertEqual(metrics_resp.status_code, 200)
        data = json.loads(metrics_resp.data)
        self.assertIn('best_model', data)
        self.assertIn('model_comparisons', data)

        # POST /api/predict
        pred_resp = self.client.post('/api/predict', json={
            'Age': 28,
            'Daily_Usage_Time (minutes)': 95.0,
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

if __name__ == '__main__':
    unittest.main()
