from pymongo import MongoClient

client = MongoClient('mongodb://localhost:27017/social_media_behaviour_db')
db = client['social_media_behaviour_db']

preds = list(db['predictions'].find({}).sort('created_at', 1))
print('==============================================================================')
print('                 COMPLETE DATABASE PREDICTION RECORDS AUDIT')
print('==============================================================================')
print(f'Total Prediction Records in MongoDB: {len(preds)}')

legacy = [p for p in preds if p.get('is_legacy') or p.get('prediction_type') == 'dominant_emotion']
current = [p for p in preds if not p.get('is_legacy') and p.get('prediction_type') == 'activity_tier']

print(f'Legacy Emotion Records (v1.0):       {len(legacy)}')
print(f'Current Activity Records (v2.0):     {len(current)}')
print('------------------------------------------------------------------------------')
print('LEGACY PREDICTIONS (v1.0 Emotion Model - Preserved Safely without Conversion):')
for idx, p in enumerate(legacy, 1):
    doc_id = str(p['_id'])
    email = p.get('user_email', 'guest')
    label = p.get('prediction', '')
    ver = p.get('model_version', 'v1.0-emotion')
    dt = p.get('created_at')
    print(f'  {idx:2d}. ID: {doc_id} | User: {email:32s} | Emotion: {label:12s} | Ver: {ver} | Date: {dt}')

print('------------------------------------------------------------------------------')
print('CURRENT PREDICTIONS (v2.0 Activity Model - Active Analytics):')
for idx, p in enumerate(current, 1):
    doc_id = str(p['_id'])
    email = p.get('user_email', 'guest')
    label = p.get('prediction', '')
    ver = p.get('model_version', 'v2.0-activity')
    dt = p.get('created_at')
    print(f'  {idx:2d}. ID: {doc_id} | User: {email:32s} | Tier:    {label:15s} | Ver: {ver} | Date: {dt}')
print('==============================================================================')
