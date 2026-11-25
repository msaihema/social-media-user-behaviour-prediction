import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app import app, detect_distribution_status
import json

client = app.test_client()

test_cases = [
    {
        'title': '1. Normal In-Distribution User',
        'input': {'Age': 26, 'Gender': 'Female', 'Platform': 'Instagram', 'Posts_Per_Day': 3, 'Likes_Received_Per_Day': 35, 'Comments_Received_Per_Day': 12, 'Messages_Sent_Per_Day': 20}
    },
    {
        'title': '2. Exact Minimum Training Boundary',
        'input': {'Age': 21, 'Gender': 'Female', 'Platform': 'LinkedIn', 'Posts_Per_Day': 1, 'Likes_Received_Per_Day': 5, 'Comments_Received_Per_Day': 2, 'Messages_Sent_Per_Day': 8}
    },
    {
        'title': '3. Exact Maximum Training Boundary',
        'input': {'Age': 35, 'Gender': 'Male', 'Platform': 'Instagram', 'Posts_Per_Day': 8, 'Likes_Received_Per_Day': 110, 'Comments_Received_Per_Day': 40, 'Messages_Sent_Per_Day': 50}
    },
    {
        'title': '4. User Reported Case (Passive Lurker, All Zeros, Age 19, Instagram Female)',
        'input': {'Age': 19, 'Gender': 'Female', 'Platform': 'Instagram', 'Posts_Per_Day': 0, 'Likes_Received_Per_Day': 0, 'Comments_Received_Per_Day': 0, 'Messages_Sent_Per_Day': 0}
    },
    {
        'title': '5. Partial Zero (0 Posts, but Normal Engagement)',
        'input': {'Age': 25, 'Gender': 'Male', 'Platform': 'Twitter', 'Posts_Per_Day': 0, 'Likes_Received_Per_Day': 30, 'Comments_Received_Per_Day': 10, 'Messages_Sent_Per_Day': 15}
    },
    {
        'title': '6. Extreme High Outlier (Age 60, 50 Posts, 500 Likes)',
        'input': {'Age': 60, 'Gender': 'Male', 'Platform': 'Facebook', 'Posts_Per_Day': 50, 'Likes_Received_Per_Day': 500, 'Comments_Received_Per_Day': 100, 'Messages_Sent_Per_Day': 200}
    },
    {
        'title': '7. Unusual Combination (0 Posts, 150 Likes, 0 Comments, 5 Messages, Snapchat)',
        'input': {'Age': 22, 'Gender': 'Non-binary', 'Platform': 'Snapchat', 'Posts_Per_Day': 0, 'Likes_Received_Per_Day': 150, 'Comments_Received_Per_Day': 0, 'Messages_Sent_Per_Day': 5}
    }
]

print("==============================================================================")
print("             EXTENSIVE OUT-OF-DISTRIBUTION & RELIABILITY TEST REPORT")
print("==============================================================================")

for tc in test_cases:
    data = tc['input']
    ood_res = detect_distribution_status(data)

    # Test via API
    api_res = client.post('/api/predict', json=data)
    api_data = json.loads(api_res.data)

    print(f"\nCASE: {tc['title']}")
    print(f"  Input: {data}")
    print(f"  Model Prediction:   {api_data['prediction']} (Confidence: {api_data['confidence']}%)")
    print(f"  Probabilities:      {api_data['probabilities']}")
    print(f"  OOD Flag:           {api_data['is_out_of_distribution']}")
    print(f"  Passive Lurker:     {api_data['is_lurker']}")
    print(f"  Reliability Rating: {api_data['reliability']}")

    if ood_res['is_ood']:
        print(f"  OOD Fields Detected ({len(ood_res['ood_fields'])}):")
        for f in ood_res['ood_fields']:
            print(f"    - {f['label']}: submitted={f['submitted']}, training range=[{f['min']} - {f['max']} {f['unit']}] -> {f['issue']}")
    else:
        print("  Status: Supported within verified training data bounds.")

print("\n==============================================================================")
print("                      ALL TEST SCENARIOS EVALUATED CLEANLY")
print("==============================================================================")
