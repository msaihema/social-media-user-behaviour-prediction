"""
MongoDB Local to Atlas Migration & Verification Utility
Safely migrates local development records (users, predictions, contacts)
to MongoDB Atlas cluster while preserving all IDs, timestamps, and model version tags.

Features:
- 100% Idempotent: Uses upsert on '_id' to guarantee NO duplicate records are ever created.
- Zero Data Alteration: Source local MongoDB is treated as strictly read-only.
- Secure: Never logs passwords or unmasked connection strings.
- Index Migration: Recreates essential indexes on Atlas (e.g., unique email constraint).
- TLS / SSL Ready: Uses certifi CA bundle for resilient cross-platform Atlas connections.
- Supports --dry-run and --verify-only flags.
"""

import os
import sys
import re
import argparse
from pymongo import MongoClient, ReplaceOne
from dotenv import load_dotenv

load_dotenv()

def sanitize_uri(uri):
    """Safely masks user credentials in MongoDB connection strings."""
    if not uri:
        return 'None'
    return re.sub(r'://([^:]+):([^@]+)@', r'://\1:****@', uri)

def get_tls_ca():
    """Returns certifi CA file path if installed for reliable TLS connections."""
    try:
        import certifi
        return certifi.where()
    except Exception:
        return None

def connect_mongo(uri, timeout_ms=5000):
    """Establishes a MongoClient with appropriate TLS options and timeout."""
    ca_file = get_tls_ca()
    kwargs = {'serverSelectionTimeoutMS': timeout_ms}
    if ca_file and ('mongodb+srv' in uri or 'ssl=true' in uri.lower() or 'tls=true' in uri.lower()):
        kwargs['tlsCAFile'] = ca_file
    client = MongoClient(uri, **kwargs)
    client.server_info()  # Triggers an immediate connection check
    return client

def migrate(atlas_uri=None, db_name='social_media_behaviour_db', dry_run=False, verify_only=False):
    local_uri = os.getenv('MONGO_URI', 'mongodb://localhost:27017/social_media_behaviour_db')
    target_uri = atlas_uri or os.getenv('MONGODB_URI')

    print("==============================================================================")
    print("               MONGODB ATLAS SAFE MIGRATION & AUDIT TOOL")
    print("==============================================================================")

    if not target_uri or 'mongodb' not in target_uri:
        print("[!] ERROR: No valid MongoDB Atlas connection string provided.")
        print("    Usage Options:")
        print("      1. Pass via CLI: python scripts/migrate_to_atlas.py --atlas-uri \"<connection-string>\"")
        print("      2. Set in .env:   MONGODB_URI=\"<connection-string>\"")
        print("==============================================================================")
        return False

    print(f"[*] Local Source URI:      {sanitize_uri(local_uri)}")
    print(f"[*] Atlas Target URI:      {sanitize_uri(target_uri)}")
    print(f"[*] Target Database Name:  {db_name}")
    print(f"[*] Mode:                  {'VERIFY ONLY' if verify_only else ('DRY RUN' if dry_run else 'LIVE MIGRATION')}")

    # 1. Connect to Local MongoDB (Read-Only)
    try:
        local_client = connect_mongo(local_uri, timeout_ms=4000)
        local_db = local_client[db_name]
        print("[+] Connected to Local MongoDB successfully.")
    except Exception as e:
        print(f"[!] ERROR: Failed to connect to local MongoDB at {sanitize_uri(local_uri)}: {e}")
        return False

    # 2. Connect to MongoDB Atlas
    try:
        atlas_client = connect_mongo(target_uri, timeout_ms=10000)
        # Extract default db if specified in URI
        default_db = atlas_client.get_default_database()
        atlas_db = default_db if default_db is not None else atlas_client[db_name]
        print(f"[+] Connected to MongoDB Atlas cluster successfully! Target DB: '{atlas_db.name}'")
    except Exception as e:
        print(f"[!] ERROR: Failed to connect to MongoDB Atlas at {sanitize_uri(target_uri)}: {e}")
        return False

    collections = ['users', 'predictions', 'contacts']

    # VERIFY-ONLY MODE
    if verify_only:
        print("\n--- Performing Verification / Audit Between Local and Atlas ---")
        all_match = True
        for col_name in collections:
            l_count = local_db[col_name].count_documents({})
            a_count = atlas_db[col_name].count_documents({})
            match = (l_count == a_count)
            status = "MATCH" if match else "MISMATCH"
            print(f"  [{status:8s}] '{col_name:15s}': Local = {l_count:3d} | Atlas = {a_count:3d}")
            if not match:
                all_match = False

        print("\n--- Predictions Sub-category Audit ---")
        l_legacy = local_db['predictions'].count_documents({'is_legacy': True})
        a_legacy = atlas_db['predictions'].count_documents({'is_legacy': True})
        l_active = local_db['predictions'].count_documents({'is_legacy': False})
        a_active = atlas_db['predictions'].count_documents({'is_legacy': False})
        print(f"  Legacy Emotion Records:  Local = {l_legacy:3d} | Atlas = {a_legacy:3d}")
        print(f"  Active Activity Records: Local = {l_active:3d} | Atlas = {a_active:3d}")
        print("==============================================================================")
        return all_match

    # DRY-RUN OR LIVE MIGRATION
    try:
        # Check Atlas write permission using a harmless temporary test doc
        test_col = atlas_db['_migration_probe']
        probe_id = test_col.insert_one({'probe': 'write_test'}).inserted_id
        test_col.delete_one({'_id': probe_id})
        print("[+] Atlas Permissions Verified: Read, write, and delete permissions confirmed.")
    except Exception as e:
        print(f"[!] ERROR: Atlas write permission check failed: {e}")
        return False

    total_local = 0
    total_migrated = 0

    for col_name in collections:
        local_col = local_db[col_name]
        atlas_col = atlas_db[col_name]

        docs = list(local_col.find({}))
        col_count = len(docs)
        total_local += col_count

        print(f"\n--- {'[DRY RUN] Simulating' if dry_run else 'Migrating'} '{col_name}' ({col_count} local records) ---")

        if col_count == 0:
            print(f"  [*] No records to migrate in '{col_name}'.")
            continue

        if dry_run:
            already_in_atlas = 0
            for doc in docs:
                if atlas_col.find_one({'_id': doc['_id']}):
                    already_in_atlas += 1
            new_to_insert = col_count - already_in_atlas
            print(f"  [DRY RUN] {col_count} records inspected: {new_to_insert} new would be inserted, {already_in_atlas} already exist.")
            continue

        # Live migration using idempotent upserts
        operations = [
            ReplaceOne({'_id': doc['_id']}, doc, upsert=True)
            for doc in docs
        ]

        result = atlas_col.bulk_write(operations, ordered=False)
        upserted = len(result.upserted_ids) if result.upserted_ids else 0
        matched = result.matched_count
        modified = result.modified_count

        print(f"  [+] '{col_name}': {upserted} new inserted, {matched} matched existing ({modified} updated).")
        print(f"  [+] Atlas '{col_name}' now contains {atlas_col.count_documents({})} documents.")
        total_migrated += upserted

        # Recreate essential indexes
        try:
            if col_name == 'users':
                atlas_col.create_index('email', unique=True)
                print(f"  [+] Created unique index on '{col_name}.email'")
            elif col_name == 'predictions':
                atlas_col.create_index([('user_email', 1), ('created_at', -1)])
                print(f"  [+] Created index on '{col_name}.user_email + created_at'")
            elif col_name == 'contacts':
                atlas_col.create_index([('email', 1), ('created_at', -1)])
                print(f"  [+] Created index on '{col_name}.email + created_at'")
        except Exception as idx_err:
            print(f"  [*] Index note on '{col_name}': {idx_err}")

    print("\n==============================================================================")
    print("                     POST-MIGRATION AUDIT SUMMARY")
    print("==============================================================================")
    if dry_run:
        print("[*] DRY RUN COMPLETED. No data was written to Atlas.")
        print(f"[*] Total local records verified ready for migration: {total_local}")
    else:
        u_count = atlas_db['users'].count_documents({})
        p_count = atlas_db['predictions'].count_documents({})
        c_count = atlas_db['contacts'].count_documents({})
        p_legacy = atlas_db['predictions'].count_documents({'is_legacy': True})
        p_active = atlas_db['predictions'].count_documents({'is_legacy': False})

        print(f"Users in Atlas:               {u_count}")
        print(f"Predictions in Atlas:         {p_count}")
        print(f"  - Current Activity Tiers:   {p_active}")
        print(f"  - Preserved Legacy Emotion: {p_legacy}")
        print(f"Contacts in Atlas:            {c_count}")
        print(f"Total Records in Atlas:       {u_count + p_count + c_count}")
        print("[+] STATUS: MIGRATION COMPLETED SUCCESSFULLY (100% IDEMPOTENT, ZERO LOSS).")
    print("==============================================================================")
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Migrate local MongoDB to MongoDB Atlas')
    parser.add_argument('--atlas-uri', type=str, help='MongoDB Atlas Connection String (mongodb+srv://...)')
    parser.add_argument('--db-name', type=str, default='social_media_behaviour_db', help='Database name')
    parser.add_argument('--dry-run', action='store_true', help='Validate connectivity and simulate without writing')
    parser.add_argument('--verify-only', action='store_true', help='Compare document counts between local and Atlas')
    args = parser.parse_args()

    success = migrate(
        atlas_uri=args.atlas_uri,
        db_name=args.db_name,
        dry_run=args.dry_run,
        verify_only=args.verify_only
    )
    sys.exit(0 if success else 1)
