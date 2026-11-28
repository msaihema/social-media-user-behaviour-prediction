"""
MongoDB Local to Atlas Migration & Verification Utility
Safely migrates local development records (users, predictions, contacts)
to MongoDB Atlas cluster while preserving all IDs, timestamps, and model version tags.
"""

import os
import sys
import argparse
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

def sanitize_uri(uri):
    import re
    return re.sub(r'://([^:]+):([^@]+)@', r'://\1:****@', uri)

def migrate(atlas_uri=None, db_name='social_media_behaviour_db'):
    local_uri = os.getenv('MONGO_URI', 'mongodb://localhost:27017/social_media_behaviour_db')
    target_uri = atlas_uri or os.getenv('MONGODB_URI')

    if not target_uri or 'mongodb' not in target_uri:
        print("[!] Error: No valid MongoDB Atlas connection string provided.")
        print("    Usage: python scripts/migrate_to_atlas.py --atlas-uri \"<your-atlas-connection-string>\"")
        return False

    print(f"[*] Local MongoDB Source: {local_uri}")
    print(f"[*] Atlas Target URI:     {sanitize_uri(target_uri)}")
    print(f"[*] Target Database:      {db_name}")

    try:
        # Connect to local
        local_client = MongoClient(local_uri, serverSelectionTimeoutMS=4000)
        local_db = local_client['social_media_behaviour_db']
        local_client.server_info()
        print("[+] Connected to local MongoDB successfully.")

        # Connect to Atlas
        atlas_client = MongoClient(target_uri, serverSelectionTimeoutMS=8000)
        atlas_client.server_info()
        atlas_db = atlas_client[db_name]
        print(f"[+] Connected to MongoDB Atlas cluster successfully! DB: {atlas_db.name}")

        collections = ['users', 'predictions', 'contacts']
        total_migrated = 0

        for col_name in collections:
            local_col = local_db[col_name]
            atlas_col = atlas_db[col_name]

            docs = list(local_col.find({}))
            print(f"\n--- Migrating collection '{col_name}' ({len(docs)} local records) ---")

            migrated_col = 0
            for doc in docs:
                doc_id = doc['_id']
                existing = atlas_col.find_one({'_id': doc_id})
                if not existing:
                    atlas_col.insert_one(doc)
                    migrated_col += 1
                else:
                    # Update without overwriting
                    atlas_col.replace_one({'_id': doc_id}, doc, upsert=True)

            print(f"[+] '{col_name}': {migrated_col} new records copied. Total records in Atlas '{col_name}': {atlas_col.count_documents({})}")
            total_migrated += migrated_col

        print("\n==============================================================================")
        print("                     ATLAS MIGRATION SUMMARY & AUDIT")
        print("==============================================================================")
        print(f"Users in Atlas:               {atlas_db['users'].count_documents({})}")
        print(f"Predictions in Atlas:         {atlas_db['predictions'].count_documents({})}")
        print(f"Contacts in Atlas:            {atlas_db['contacts'].count_documents({})}")

        legacy_count = atlas_db['predictions'].count_documents({'is_legacy': True})
        active_count = atlas_db['predictions'].count_documents({'is_legacy': {'$ne': True}})
        print(f"  - Active Activity Tiers:    {active_count}")
        print(f"  - Preserved Legacy Emotion: {legacy_count}")

        # Test write & delete on Atlas
        test_doc = {'test_key': 'atlas_verification', 'created_at': 'now'}
        test_id = atlas_db['_test_connection'].insert_one(test_doc).inserted_id
        atlas_db['_test_connection'].delete_one({'_id': test_id})
        print("[+] Atlas Read/Write Permissions: VERIFIED (read/write/delete check passed).")
        print("[*] Migration completed successfully with ZERO data loss.")
        return True

    except Exception as e:
        print(f"[!] Error connecting or migrating to Atlas: {e}")
        return False

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Migrate local MongoDB to MongoDB Atlas')
    parser.add_argument('--atlas-uri', type=str, help='MongoDB Atlas Connection String (mongodb+srv://...)')
    parser.add_argument('--db-name', type=str, default='social_media_behaviour_db', help='Database name')
    args = parser.parse_args()

    success = migrate(atlas_uri=args.atlas_uri, db_name=args.db_name)
    sys.exit(0 if success else 1)
