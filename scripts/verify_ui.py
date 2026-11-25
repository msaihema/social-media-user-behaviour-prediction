import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app import app
import re

client = app.test_client()

with client.session_transaction() as sess:
    sess['user_id'] = '6afd6b5dfadf84505f5ec859'
    sess['user_name'] = 'hema'
    sess['user_email'] = 'msaihema@gmail.com'

dash_resp = client.get('/dashboard')
dash_html = dash_resp.data.decode('utf-8')
print("Dashboard status:", dash_resp.status_code)
m_total = re.search(r'<h3 class="fw-extrabold text-purple mb-0">(\d+)</h3>', dash_html)
print("Total predictions displayed:", m_total.group(1) if m_total else "Not found")
m_tier = re.search(r'<h3 class="fw-extrabold text-purple mb-0">([A-Za-z ]+)</h3>\s*<div class="text-muted small fw-semibold">Primary Activity Tier</div>', dash_html)
print("Primary activity tier:", m_tier.group(1) if m_tier else "Not found")
print("Archive Notice in Dashboard:", 'Historical Model Records Preserved' in dash_html)

hist_resp = client.get('/history')
hist_html = hist_resp.data.decode('utf-8')
print("\nHistory status:", hist_resp.status_code)
print("Has Active Predictions section:", 'Active Predictions (3-Tier Activity Model)' in hist_html)
print("Has Archived Legacy section:", 'Archived Legacy Predictions (v1.0 Emotion Model)' in hist_html)
m_act = re.search(r'(\d+ Active Records?)', hist_html)
print("Active Records text:", m_act.group(1) if m_act else "Not found")
m_leg = re.search(r'(\d+ Archived Records?)', hist_html)
print("Archived Records text:", m_leg.group(1) if m_leg else "Not found")

# View the legacy record
legacy_id = '6afd6b96fadf84505f5ec85a'
result_resp = client.get(f'/result/{legacy_id}')
result_html = result_resp.data.decode('utf-8')
print("\nLegacy result view status:", result_resp.status_code)
print("Displays original label Neutral:", 'Neutral' in result_html)
print("Displays Archived Legacy notice:", 'Archived Legacy Prediction' in result_html)
print("Preserved Historical Record notice:", 'Preserved Historical Record (No Conversion)' in result_html)
