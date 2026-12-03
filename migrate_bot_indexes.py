"""Owner-run index migration. Dry run by default; never prints the connection URI."""
import argparse
import os

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, help="Explicit target database name")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--confirm-backup", action="store_true")
    args = parser.parse_args()
    if args.apply and not args.confirm_backup:
        parser.error("--apply requires --confirm-backup")
    load_dotenv()
    uri = os.getenv("BOT_MONGODB_URI")
    if not uri:
        parser.error("BOT_MONGODB_URI must be configured")
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    try:
        db = client[args.database]
        print(f"Target database: {db.name}; mode: {'apply' if args.apply else 'dry-run'}")
        for name in ("bot_messages", "bot_conversations"):
            print(f"{name}: expiresAt ascending, TTL 0 seconds")
            if args.apply:
                db[name].create_index([("expiresAt", ASCENDING)], expireAfterSeconds=0, name="expires_at_ttl")
    finally:
        client.close()


if __name__ == "__main__":
    main()
