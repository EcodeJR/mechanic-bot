"""Opt-in WhatsApp webhook with authenticated delivery and durable state."""
import hashlib
import hmac
import json
import os
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import requests
from fastapi import HTTPException, Request
from google.genai import types
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError
from starlette.concurrency import run_in_threadpool

TIMEOUT = (5, 15)
SESSION_LIFETIME = timedelta(hours=24)
MESSAGE_LIFETIME = timedelta(days=7)


def configuration():
    values = {name: os.getenv(name, "") for name in (
        "META_APP_SECRET", "BOT_STATE_HMAC_KEY", "BOT_MONGODB_URI", "BOT_MONGODB_DATABASE",
        "PARTFINDR_API_URL", "PARTFINDR_BOT_SECRET", "WHATSAPP_TOKEN", "WHATSAPP_PHONE_ID",
    )}
    if any(not value for value in values.values()):
        raise RuntimeError("Bot reliability configuration is incomplete")
    return values


def signature_valid(body, signature, secret):
    if not secret or not signature or not re.fullmatch(r"sha256=[0-9a-f]{64}", signature):
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def identity(value, key):
    return hmac.new(key.encode(), value.encode(), hashlib.sha256).hexdigest()


def send_message(cfg, recipient, text):
    response = requests.post(
        f"https://graph.facebook.com/v19.0/{cfg['WHATSAPP_PHONE_ID']}/messages",
        headers={"Authorization": f"Bearer {cfg['WHATSAPP_TOKEN']}"},
        json={"messaging_product": "whatsapp", "to": recipient, "type": "text", "text": {"body": text}},
        timeout=TIMEOUT,
    )
    response.raise_for_status()


def search(cfg, query):
    response = requests.post(
        cfg["PARTFINDR_API_URL"].rstrip("/") + "/bot/search",
        headers={"X-Bot-Secret": cfg["PARTFINDR_BOT_SECRET"]},
        json={"partName": query[:160]}, timeout=TIMEOUT,
    )
    response.raise_for_status()
    data = response.json().get("data")
    if not isinstance(data, list):
        raise ValueError("Unexpected marketplace response")
    return data


def format_results(results):
    lines = ["Here are possible matches:"]
    for item in results[:3]:
        lines.append(f"{item.get('partName', 'Part')} | {item.get('sellerName', 'Seller')} | "
                     f"NGN {item.get('price', 'ask seller')} | {item.get('sellerLocation', 'Location unavailable')}\n"
                     f"{item.get('productPageUrl', '')}")
    lines.append("Please confirm fitment, availability and the current price with the seller.")
    return "\n\n".join(lines)


def image_description(cfg, message, gemini):
    media_id = message["image"]["id"]
    if not isinstance(media_id, str) or not media_id.isdecimal():
        raise ValueError("Invalid media id")
    headers = {"Authorization": f"Bearer {cfg['WHATSAPP_TOKEN']}"}
    meta = requests.get(f"https://graph.facebook.com/v19.0/{media_id}", headers=headers, timeout=TIMEOUT)
    meta.raise_for_status()
    url = meta.json()["url"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or not (
        parsed.hostname == "facebook.com" or parsed.hostname.endswith(".facebook.com") or
        parsed.hostname == "fbcdn.net" or parsed.hostname.endswith(".fbcdn.net")
    ):
        raise ValueError("Invalid media host")
    media = requests.get(url, headers=headers, timeout=TIMEOUT, allow_redirects=False, stream=True)
    media.raise_for_status()
    content = bytearray()
    try:
        for chunk in media.iter_content(65536):
            content.extend(chunk)
            if len(content) > 5 * 1024 * 1024:
                raise ValueError("Image too large")
    finally:
        media.close()
    part = types.Part.from_bytes(data=bytes(content), mime_type="image/jpeg")
    result = gemini.models.generate_content(
        model="gemini-2.0-flash", contents=[part, "Suggest the likely car part and say if uncertain."],
        config=types.GenerateContentConfig(http_options=types.HttpOptions(timeout=15000)),
    )
    return "[Customer image; uncertain AI description: " + result.text[:1000] + "]"


def reply_for(cfg, message, history, groq, gemini):
    kind = message.get("type")
    if kind == "text":
        text = str(message.get("text", {}).get("body", "")).strip()[:2000]
        if not text:
            return "Please send a short description of what you need.", history
    elif kind == "image":
        try:
            text = image_description(cfg, message, gemini)
        except Exception:
            return "I couldn't read that photo just now. Please try again or describe the part.", history
    else:
        return "Please send a text message or a photo of the part you need.", history
    history = (history + [{"role": "user", "content": text}])[-10:]
    prompt = ("You help customers find car parts. Respond as JSON with intent CHAT or SEARCH, "
              "reply for CHAT, and search_part and search_model for SEARCH. Ask for missing details. "
              "Never claim a diagnosis or fitment is certain.")
    try:
        result = groq.with_options(timeout=15, max_retries=0).chat.completions.create(
            model="llama-3.1-8b-instant", messages=[{"role": "system", "content": prompt}] + history,
            response_format={"type": "json_object"},
        )
        parsed = json.loads(result.choices[0].message.content)
        if parsed.get("intent") == "CHAT" and isinstance(parsed.get("reply"), str):
            reply = parsed["reply"][:3000]
        elif parsed.get("intent") == "SEARCH" and parsed.get("search_part"):
            query = " ".join(str(parsed.get(k) or "") for k in ("search_part", "search_model")).strip()
            try:
                results = search(cfg, query)
                reply = format_results(results) if results else "I couldn't find a match. Please check the part and vehicle details, or try a part number."
            except (requests.RequestException, ValueError, TypeError):
                reply = "The marketplace search is temporarily unavailable. Please try again shortly."
        else:
            reply = "Could you describe the part and your vehicle model?"
    except Exception:
        reply = "I'm having trouble understanding right now. Please try again shortly."
    return reply, (history + [{"role": "assistant", "content": reply}])[-10:]


def process_message(cfg, db, message, groq, gemini):
    message_id, sender = message.get("id"), message.get("from")
    if not isinstance(message_id, str) or not isinstance(sender, str) or not message_id or not sender:
        return
    now = datetime.now(timezone.utc)
    key = identity(message_id, cfg["BOT_STATE_HMAC_KEY"])
    sender_key = identity(sender, cfg["BOT_STATE_HMAC_KEY"])
    try:
        db.bot_messages.insert_one({"_id": key, "expiresAt": now + MESSAGE_LIFETIME})
    except DuplicateKeyError:
        return
    session = db.bot_conversations.find_one({"_id": sender_key, "expiresAt": {"$gt": now}}) or {}
    assistance_enabled = os.getenv("BOT_ASSISTANCE_ENABLED", "false").lower() == "true"
    if assistance_enabled:
        from assistance import respond
        reply, history, referral_state = respond(cfg, message, session, groq, gemini)
    else:
        reply, history = reply_for(cfg, message, session.get("history", []), groq, gemini)
        referral_state = None
    updates = {"history": history, "expiresAt": now + SESSION_LIFETIME}
    if assistance_enabled:
        updates["referralState"] = referral_state
    db.bot_conversations.update_one({"_id": sender_key}, {"$set": updates}, upsert=True)
    try:
        send_message(cfg, sender, reply)
    except requests.RequestException:
        # A timeout cannot establish whether Meta accepted the message; do not resend automatically.
        return


def handle_payload(cfg, payload, groq, gemini):
    client = MongoClient(cfg["BOT_MONGODB_URI"], serverSelectionTimeoutMS=5000, connectTimeoutMS=5000,
                         socketTimeoutMS=5000, tz_aware=True)
    try:
        db = client[cfg["BOT_MONGODB_DATABASE"]]
        for collection in (db.bot_messages, db.bot_conversations):
            indexes = list(collection.list_indexes())
            if not any(dict(index["key"]) == {"expiresAt": 1} and index.get("expireAfterSeconds") == 0
                       for index in indexes):
                raise RuntimeError("Bot retention index is missing")
        entries = payload.get("entry", [])
        if not isinstance(entries, list):
            raise ValueError("Invalid entries")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("changes", []), list):
                continue
            for change in entry.get("changes", []):
                if not isinstance(change, dict) or not isinstance(change.get("value"), dict):
                    continue
                messages = change["value"].get("messages", [])
                if isinstance(messages, list):
                    for message in messages:
                        if isinstance(message, dict):
                            process_message(cfg, db, message, groq, gemini)
    finally:
        client.close()


async def receive_reliable_webhook(request: Request, groq, gemini):
    try:
        cfg = configuration()
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Bot configuration unavailable")
    length = request.headers.get("content-length")
    if length and (not length.isdecimal() or int(length) > 1024 * 1024):
        raise HTTPException(status_code=413, detail="Request too large")
    body = await request.body()
    if len(body) > 1024 * 1024:
        raise HTTPException(status_code=413, detail="Request too large")
    if not signature_valid(body, request.headers.get("X-Hub-Signature-256"), cfg["META_APP_SECRET"]):
        raise HTTPException(status_code=403, detail="Invalid signature")
    try:
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise ValueError("Invalid payload")
        await run_in_threadpool(handle_payload, cfg, payload, groq, gemini)
    except (ValueError, TypeError, KeyError):
        raise HTTPException(status_code=400, detail="Invalid payload")
    except (PyMongoError, RuntimeError):
        raise HTTPException(status_code=503, detail="Bot storage unavailable")
    return {"status": "ok"}
