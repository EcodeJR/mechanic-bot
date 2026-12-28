"""Consent-based mechanic referrals and cautious conversational help."""
import json
import os
import re

import requests

from reliable import TIMEOUT, image_description, search, format_results

YES = {"yes", "yes please", "sure", "okay", "ok", "please", "yes pls"}
NO = {"no", "no thanks", "not now", "no thank you"}
HAZARDS = ("brake failure", "brake failed", "brakes failed", "brakes not working", "brake not working", "can't stop", "cannot stop", "smoke", "fire", "fuel leak", "petrol leak", "steering failed", "steering locked", "overheating", "overheated")
SAFETY_COMPONENTS = ("brake", "steering", "airbag", "fuel", "petrol", "high voltage", "hybrid battery", "jack up", "under the car")
REPAIR_REQUESTS = ("repair", "replace", "remove", "fix", "adjust", "install", "disconnect", "change", "how do i", "how to")


def mechanic_results(cfg, *, city=None, area=None, latitude=None, longitude=None, radius_metres=10000):
    base = cfg["PARTFINDR_API_URL"].rstrip("/")
    if latitude is not None:
        response = requests.post(base + "/bot/mechanics/nearby", headers={"X-Bot-Secret": cfg["PARTFINDR_BOT_SECRET"]},
                                 json={"latitude": latitude, "longitude": longitude, "radiusMetres": radius_metres}, timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json().get("data")
    else:
        response = requests.get(base + "/mechanic/public", params={"city": city, "area": area, "limit": 5}, timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json().get("data", {}).get("items")
    if not isinstance(data, list):
        raise ValueError("Invalid mechanic response")
    return data


def format_mechanics(items):
    if not items:
        return "I couldn't find an approved mechanic for that location. You can try another area or city."
    web = os.getenv("PARTFINDR_WEB_URL", "").rstrip("/")
    if not web.startswith(("https://", "http://")):
        raise ValueError("Missing website configuration")
    lines = ["Here are some mechanic profiles you can review:"]
    for item in items[:5]:
        identifier = str(item.get("id", ""))
        if not re.fullmatch(r"[0-9a-fA-F]{24}", identifier):
            continue
        lines.append(f"{item.get('displayName', 'Mechanic')} — {item.get('area', '')}, {item.get('city', '')}\n{web}/mechanics/{identifier}")
    if len(lines) == 1:
        raise ValueError("No usable mechanic profiles")
    return "\n\n".join(lines)


def respond(cfg, message, session, groq, gemini):
    history = session.get("history", [])
    state = session.get("referralState")
    kind = message.get("type")
    text = str(message.get("text", {}).get("body", "")).strip()[:2000] if kind == "text" else ""
    answer = re.sub(r"[.!?,]+$", "", text.lower()).strip()
    if text and any(re.search(r"\b" + re.escape(hazard) + r"\b", text, re.IGNORECASE) for hazard in HAZARDS):
        return ("That could be unsafe. Stop driving when it is safe, move away from danger, and contact a qualified mechanic or emergency services if needed. Don't attempt a roadside repair. Would you like me to find a mechanic?", history, "consent")
    if text and any(part in text.lower() for part in SAFETY_COMPONENTS) and any(action in text.lower() for action in REPAIR_REQUESTS):
        return ("That work can be dangerous. Park safely and have a qualified mechanic inspect it rather than attempting the repair yourself. Would you like me to find a mechanic?", history, "consent")
    if state == "consent":
        if answer in NO:
            return "No problem. What else can I help you with?", history, None
        if answer in YES:
            return "Please share your city and area, like Abuja, Wuse, or share your WhatsApp location.", history, "location"
        return "Would you like me to find a mechanic for you? Please reply yes or no.", history, state
    if state in ("location", "wider_location"):
        if answer in NO:
            return "No problem. What else can I help you with?", history, None
        try:
            if kind == "location":
                location = message.get("location", {})
                lat, lng = location.get("latitude"), location.get("longitude")
                if isinstance(lat, bool) or isinstance(lng, bool) or not isinstance(lat, (int, float)) or not isinstance(lng, (int, float)) or not -90 <= lat <= 90 or not -180 <= lng <= 180:
                    return "I couldn't read that location. Please send your city and area.", history, state
                if state == "wider_location":
                    items = mechanic_results(cfg, latitude=lat, longitude=lng, radius_metres=25000)
                else:
                    items = mechanic_results(cfg, latitude=lat, longitude=lng)
            else:
                parts = [part.strip() for part in text.split(",", 1)]
                if len(parts) != 2 or not all(parts) or any(len(part) > 80 for part in parts):
                    return "Please send your city and area separated by a comma, or share your WhatsApp location.", history, state
                items = mechanic_results(cfg, city=parts[0], area=parts[1])
            if not items and kind == "location" and state == "location":
                return "I couldn't find a mechanic within 10 km. Share your location again to search within 25 km, or send your city and area.", history, "wider_location"
            return format_mechanics(items), history, None
        except (requests.RequestException, ValueError, TypeError, KeyError):
            return "I can't search for mechanics right now. Please try again later.", history, None
    if kind == "location":
        return "Would you like me to find a mechanic for you? Please reply yes or no before sharing your location.", history, "consent"
    if kind == "image":
        try:
            text = image_description(cfg, message, gemini)
        except Exception:
            return "I couldn't read that photo. Please try again or describe the issue.", history, None
    elif kind != "text" or not text:
        return "Please send a text message or a photo so I can help.", history, None
    history = (history + [{"role": "user", "content": text}])[-10:]
    prompt = ("You are a friendly PartFindr assistant speaking clear everyday Nigerian English. "
              "Help with cars and parts, ask clarifying questions, and never claim a certain diagnosis. "
              "For hazards advise stopping safely and seeing a mechanic. Never give dangerous repair instructions. "
              "Return JSON: intent CHAT, SEARCH or OFFER_MECHANIC; reply for CHAT; search_part and search_model for SEARCH. "
              "Use OFFER_MECHANIC when a referral is appropriate. Never ask for location without consent.")
    try:
        result = groq.with_options(timeout=15, max_retries=0).chat.completions.create(
            model="llama-3.1-8b-instant", messages=[{"role": "system", "content": prompt}] + history,
            response_format={"type": "json_object"})
        parsed = json.loads(result.choices[0].message.content)
        if parsed.get("intent") == "OFFER_MECHANIC":
            reply, state = "Would you like me to find a mechanic for you?", "consent"
        elif parsed.get("intent") == "SEARCH" and parsed.get("search_part"):
            query = " ".join(str(parsed.get(k) or "") for k in ("search_part", "search_model")).strip()
            try:
                matches = search(cfg, query)
                reply = format_results(matches) if matches else "I couldn't find a match. Can you share the part number or more vehicle details?"
            except (requests.RequestException, ValueError, TypeError):
                reply = "Marketplace search is temporarily unavailable. Please try again shortly."
        elif parsed.get("intent") == "CHAT" and isinstance(parsed.get("reply"), str):
            reply = parsed["reply"][:3000]
            if re.search(r"\b(location|city|area|address|where are you|where do you live|where is your)\b", reply, re.IGNORECASE):
                reply, state = "Would you like me to find a mechanic for you?", "consent"
        else:
            reply = "Could you tell me a little more about the car and what is happening?"
    except Exception:
        reply = "I'm having trouble answering just now. Please try again shortly."
    return reply, (history + [{"role": "assistant", "content": reply}])[-10:], state
