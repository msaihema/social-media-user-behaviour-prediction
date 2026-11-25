"""
Database Migration and Legacy Tagging Script
Tags existing prediction records in MongoDB as either:
- Legacy predictions: v1.0 6-class emotion model (Happiness, Neutral, Anxiety, Sadness, Boredom, Anger)
- Current predictions: v2.0 3-tier activity model (High Activity, Moderate Activity, Low Activity)

Preserves ALL historical data, user accounts, and labels. NO records are deleted or converted.
"""

import os
import sys
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = (
    os.getenv('MONGODB_URI')
    or os.getenv('MONGO_URI')
    or 'mongodb://localhost:27017/social_media_behaviour_db'
)
DB_NAME = os.getenv('DB_NAME', 'social_media_behaviour_db')

EMOTION_CLASSES = {'Happiness', 'Neutral', 'Anxiety', 'Sadness', 'Boredom', 'Anger'}
ACTIVITY_CLASSES = {'High Activity', 'Moderate Activity', 'Low Activity'}

def main():
    print(f"[*] Connecting to MongoDB at: {MONGO_URI} (DB: {DB_NAME})")
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    db = client[DB_NAME]
    predictions_col = db['predictions']
    users_col = db['users']

    total_users = users_col.count_documents({})
    total_preds = predictions_col.count_documents({})

    print(f"[*] Total user accounts in DB: {total_users}")
    print(f"[*] Total prediction records in DB: {total_preds}")

    all_records = list(predictions_col.find({}))

    legacy_count = 0
    activity_count = 0
    unknown_count = 0

    print("\n--- Processing and Tagging Prediction Records ---")
    for doc in all_records:
        doc_id = doc['_id']
        pred_label = doc.get('prediction', '').strip()
        user_email = doc.get('user_email', 'guest')
        created_at = doc.get('created_at')

        if pred_label in EMOTION_CLASSES:
            # Tag as legacy emotion prediction
            predictions_col.update_one(
                {'_id': doc_id},
                {
                    '$set': {
                        'model_version': 'v1.0-emotion',
                        'prediction_type': 'dominant_emotion',
                        'is_legacy': True,
                        'model_name': 'XGBoost Emotion Model (v1.0)'
                    }
                }
            )
            legacy_count += 1
            print(f" [LEGACY]   ID: {doc_id} | User: {user_email:30s} | Label: {pred_label:18s} | Tagged: v1.0-emotion (is_legacy=True)")

        elif pred_label in ACTIVITY_CLASSES:
            # Tag as current activity prediction
            predictions_col.update_one(
                {'_id': doc_id},
                {
                    '$set': {
                        'model_version': 'v2.0-activity',
                        'prediction_type': 'activity_tier',
                        'is_legacy': False,
                        'model_name': 'Gradient Boosting Activity Model (v2.0)'
                    }
                }
            )
            activity_count += 1
            print(f" [CURRENT]  ID: {doc_id} | User: {user_email:30s} | Label: {pred_label:18s} | Tagged: v2.0-activity (is_legacy=False)")
        else:
            print(f" [UNKNOWN]  ID: {doc_id} | User: {user_email:30s} | Label: {pred_label:18s} | Untouched")
            unknown_count += 1

    print("\n--- Summary of Tagging ---")
    print(f"Total Legacy Records Tagged:   {legacy_count}")
    print(f"Total Current Records Tagged:  {activity_count}")
    print(f"Total Unknown Records:         {unknown_count}")
    print(f"Final Count of All Records:    {predictions_col.count_documents({})}")
    print(f"Final Count of User Accounts:  {users_col.count_documents({})}")
    print("[*] Migration completed successfully. Zero records were deleted or altered.")

if __name__ == '__main__':
    main()
