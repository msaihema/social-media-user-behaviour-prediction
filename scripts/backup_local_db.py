"""
Local MongoDB Backup Script for Social Media User Behaviour Prediction
Safely creates an offline, timestamped JSON snapshot of all collections and documents
from the local MongoDB database before any migration is attempted.

Preserves BSON types (ObjectIds, Datetimes, Bools) using bson.json_util.
Read-only operation: Does NOT modify or delete any database records.
"""

import os
import sys
from datetime import datetime
from bson import json_util
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

LOCAL_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/social_media_behaviour_db')
DB_NAME = os.getenv('DB_NAME', 'social_media_behaviour_db')
BACKUP_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'backups')

def sanitize_uri(uri):
    import re
    if not uri:
        return 'None'
    return re.sub(r'://([^:]+):([^@]+)@', r'://\1:****@', uri)

def backup():
    print("==============================================================================")
    print("               LOCAL MONGODB OFFLINE BACKUP UTILITY")
    print("==============================================================================")
    print(f"[*] Target Local Database: {DB_NAME}")
    print(f"[*] Connection Endpoint:   {sanitize_uri(LOCAL_URI)}")

    try:
        client = MongoClient(LOCAL_URI, serverSelectionTimeoutMS=4000)
        client.server_info()
        db = client[DB_NAME]
        print("[+] Successfully connected to local MongoDB.")
    except Exception as e:
        print(f"[!] ERROR: Unable to connect to local MongoDB: {e}")
        return False

    os.makedirs(BACKUP_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_file = os.path.join(BACKUP_DIR, f"mongodb_backup_{DB_NAME}_{timestamp}.json")

    collections = ['users', 'predictions', 'contacts']
    backup_data = {
        'database': DB_NAME,
        'timestamp': datetime.now().isoformat(),
        'collections': {}
    }

    total_docs = 0
    print("\n--- Exporting Collections (Read-Only) ---")
    for col_name in collections:
        col = db[col_name]
        docs = list(col.find({}))
        backup_data['collections'][col_name] = docs
        count = len(docs)
        total_docs += count
        print(f"  [+] '{col_name:15s}': {count:3d} documents exported.")

    with open(backup_file, 'w', encoding='utf-8') as f:
        f.write(json_util.dumps(backup_data, indent=2))

    file_size_kb = os.path.getsize(backup_file) / 1024.0

    print("\n==============================================================================")
    print("                         BACKUP SUMMARY")
    print("==============================================================================")
    print(f"Total Collections Backed Up: {len(collections)}")
    print(f"Total Documents Saved:       {total_docs}")
    print(f"Backup File Created:         {backup_file}")
    print(f"Backup Size:                 {file_size_kb:.2f} KB")
    print("[+] Status: SAFE SNAPSHOT COMPLETED SUCCESSFULLY (No data was altered).")
    print("==============================================================================")
    return True

if __name__ == '__main__':
    success = backup()
    sys.exit(0 if success else 1)
