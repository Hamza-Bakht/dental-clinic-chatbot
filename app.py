import os
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from rapidfuzz import fuzz


# ----------------------------
# Setup
# ----------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY is missing. Add it to your .env file.")
    st.stop()

client = OpenAI(api_key=OPENAI_API_KEY)


# ----------------------------
# File loading
# ----------------------------

BASE_DIR = Path(__file__).parent
PROJECT_ROOT = BASE_DIR.parent
PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.md"
LEGACY_PROMPT_PATH = PROJECT_ROOT / "prompts" / "prompts.md"
CLINIC_INFO_PATH = PROJECT_ROOT / "data" / "clinic_info.md"
SERVICES_PATH = PROJECT_ROOT / "data" / "services.json"
LEADS_PATH = BASE_DIR / "leads.csv"

GENERIC_TERMS = {
    "face",
    "skin",
    "laser",
    "service",
    "services",
    "treatment",
    "available",
    "price",
    "cost",
    "how",
    "much",
    "details",
    "procedure",
    "options",
    "hands",
    "feet",
}

GENERIC_SERVICE_TERMS = {
    "face",
    "skin",
    "laser",
    "service",
    "services",
    "treatment",
    "available",
    "price",
    "cost",
    "how",
    "much",
    "details",
    "procedure",
    "options",
    "hands",
    "hand",
    "feet",
    "foot",
    "neck",
    "lip",
    "lips",
    "underarms",
    "under",
    "arms",
    "legs",
    "full",
    "half",
    "body",
    "premium",
    "standard",
    "basic",
    "signature",
    "platinum",
    "consultation",
    "appointment",
    "book",
}

BOOKING_INTENT_TERMS = {
    "book",
    "booking",
    "appointment",
    "schedule",
    "visit",
    "consultation",
    "appointment chahiye",
}


def load_text_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return path.read_text(encoding="utf-8")


def load_services(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("services.json must contain a list of services")
    return data


def get_initial_booking_state() -> dict:
    return {
        "discussed_services": [],
        "selected_services": [],
        "selected_service_variants": {},
        "selected_service_quantities": {},
        "active_service": None,
        "service_notes": {},
        "pending_confirmation": None,
        "lead": {
            "name": None,
            "phone": None,
            "preferred_date": None,
            "preferred_time": None,
            "doctor_preference": None,
            "reason": None,
        },
        "status": "not_started",
        "saved": False,
    }


def init_booking_state() -> dict:
    # Backward-compatible alias for existing calls.
    return get_initial_booking_state()


def normalize_booking_state(booking: dict) -> dict:
    default = get_initial_booking_state()
    normalized = {**default, **(booking or {})}
    normalized["lead"] = {**default["lead"], **(booking.get("lead", {}) if isinstance(booking, dict) else {})}

    selected_ids: list[str] = []
    for item in normalized.get("selected_services", []):
        if isinstance(item, dict) and item.get("id"):
            selected_ids.append(item["id"])
        elif isinstance(item, str):
            selected_ids.append(item)
    normalized["selected_services"] = selected_ids
    normalized["selected_service_variants"] = normalized.get("selected_service_variants", {})
    if not isinstance(normalized["selected_service_variants"], dict):
        normalized["selected_service_variants"] = {}
    else:
        cleaned_variants = {}
        for service_id, variant_ids in normalized["selected_service_variants"].items():
            if isinstance(variant_ids, list):
                cleaned_variants[service_id] = [variant_id for variant_id in variant_ids if isinstance(variant_id, str)]
        normalized["selected_service_variants"] = cleaned_variants
    normalized["selected_service_quantities"] = normalized.get("selected_service_quantities", {})
    if not isinstance(normalized["selected_service_quantities"], dict):
        normalized["selected_service_quantities"] = {}

    discussed_ids: list[str] = []
    for item in normalized.get("discussed_services", []):
        if isinstance(item, dict) and item.get("id"):
            discussed_ids.append(item["id"])
        elif isinstance(item, str):
            discussed_ids.append(item)
    normalized["discussed_services"] = discussed_ids

    if isinstance(normalized.get("active_service"), dict):
        normalized["active_service"] = normalized["active_service"].get("id")

    if not isinstance(normalized.get("service_notes"), dict):
        normalized["service_notes"] = {}
    if normalized.get("pending_confirmation") is not None and not isinstance(normalized.get("pending_confirmation"), dict):
        normalized["pending_confirmation"] = None

    return normalized


def get_service_by_id(service_id: str, services: list[dict]) -> dict | None:
    for service in services:
        if service.get("id") == service_id:
            return service
    return None


def get_service_display_name(service_id: str, services: list[dict]) -> str:
    service = get_service_by_id(service_id, services)
    return service.get("name", service_id) if service else service_id


def _pricing_display_for_service(service: dict) -> str:
    if not service:
        return "Price not listed"
    pricing = service.get("pricing")
    if isinstance(pricing, dict):
        return pricing.get("display", "Price not listed")
    return service.get("price") or "Price not listed"


def get_selected_variant_objects(service_id: str, services: list[dict]) -> list[dict]:
    booking = st.session_state.booking
    variant_ids = booking.get("selected_service_variants", {}).get(service_id, [])
    service = get_service_by_id(service_id, services)
    if not service:
        return []
    pricing = service.get("pricing", {})
    variants = pricing.get("variants", []) if isinstance(pricing, dict) else []
    by_id = {variant.get("id"): variant for variant in variants}
    return [by_id[variant_id] for variant_id in variant_ids if variant_id in by_id]


def extract_service_variants(user_message: str, service: dict) -> list[str]:
    pricing = service.get("pricing", {})
    if not isinstance(pricing, dict) or pricing.get("type") != "variants":
        return []

    normalized_message = _normalize(user_message)
    found: list[str] = []
    for variant in pricing.get("variants", []):
        variant_id = variant.get("id")
        if not variant_id:
            continue
        for keyword in variant.get("keywords", []):
            normalized_keyword = _normalize(str(keyword))
            if normalized_keyword and normalized_keyword in normalized_message:
                found.append(variant_id)
                break
    return list(dict.fromkeys(found))


def add_service_to_cart(
    service_id: str,
    services: list[dict],
    variants: list[str] | None = None,
    quantity: int | None = None,
) -> dict:
    booking = st.session_state.booking
    selected = booking.get("selected_services", [])
    if service_id not in selected:
        selected.append(service_id)
    booking["selected_services"] = selected

    service = get_service_by_id(service_id, services)
    if not service:
        return tool_result(False, "Service not found.", {})
    pricing = service.get("pricing", {})
    if variants and isinstance(pricing, dict) and pricing.get("type") == "variants":
        current = booking.setdefault("selected_service_variants", {}).get(service_id, [])
        booking["selected_service_variants"][service_id] = list(dict.fromkeys(current + variants))
    if quantity:
        booking.setdefault("selected_service_quantities", {})[service_id] = int(quantity)
    if not booking.get("saved"):
        booking["status"] = "collecting_details"
    return tool_result(
        True,
        f"Added {service.get('name', service_id)} to cart.",
        {"service_id": service_id, "variants": booking.get("selected_service_variants", {}).get(service_id, [])},
    )


def remove_service_from_cart(service_id: str, services: list[dict], variants: list[str] | None = None) -> dict:
    booking = st.session_state.booking
    service_name = get_service_display_name(service_id, services)
    if variants:
        current = booking.get("selected_service_variants", {}).get(service_id, [])
        booking.setdefault("selected_service_variants", {})[service_id] = [v for v in current if v not in variants]
        if not booking["selected_service_variants"][service_id]:
            booking["selected_service_variants"].pop(service_id, None)
        booking["saved"] = False
        return tool_result(True, f"Removed variants from {service_name}.", {"service_id": service_id, "variants": variants})

    booking["selected_services"] = [sid for sid in booking.get("selected_services", []) if sid != service_id]
    booking.setdefault("selected_service_variants", {}).pop(service_id, None)
    booking.setdefault("selected_service_quantities", {}).pop(service_id, None)
    booking["saved"] = False
    return tool_result(True, f"Removed {service_name} from cart.", {"service_id": service_id})


def clear_cart() -> dict:
    booking = st.session_state.booking
    booking["selected_services"] = []
    booking["selected_service_variants"] = {}
    booking["selected_service_quantities"] = {}
    booking["saved"] = False
    booking["status"] = "not_started"
    return tool_result(True, "Cart cleared.", {})


def extract_service_quantity(user_message: str, service: dict) -> int | None:
    pricing = service.get("pricing", {})
    pricing_type = pricing.get("type") if isinstance(pricing, dict) else None
    if pricing_type != "per_unit":
        return None
    unit = pricing.get("unit", "")
    normalized = _normalize(user_message)
    if unit:
        match = re.search(rf"\b(\d+)\s+{re.escape(str(unit).lower())}s?\b", normalized)
        if match:
            return int(match.group(1))
    generic_match = re.search(r"\b(\d+)\b", normalized)
    if generic_match:
        return int(generic_match.group(1))
    return None


def calculate_known_subtotal(services: list[dict]) -> tuple[int, list[str]]:
    selected_ids = st.session_state.booking.get("selected_services", [])
    subtotal = 0
    variable_notes = []

    for service_id in selected_ids:
        service = get_service_by_id(service_id, services)
        if not service:
            continue

        pricing = service.get("pricing", {})
        if isinstance(pricing, dict):
            pricing_type = pricing.get("type")
            display = pricing.get("display", "Price not listed")
            if pricing_type == "fixed":
                subtotal += int(pricing.get("amount") or 0)
            elif pricing_type in {"range", "consultation_required"}:
                variable_notes.append(f"{service.get('name')}: {display}")
            elif pricing_type == "starting_from":
                variable_notes.append(f"{service.get('name')}: {display}")
            elif pricing_type == "per_unit":
                quantity = st.session_state.booking.get("selected_service_quantities", {}).get(service_id)
                if quantity:
                    subtotal += int(pricing.get("amount") or 0) * int(quantity)
                else:
                    variable_notes.append(f"{service.get('name')}: quantity required ({display}).")
            elif pricing_type == "variants":
                selected_variants = get_selected_variant_objects(service_id, services)
                if selected_variants:
                    for variant in selected_variants:
                        variant_amount = int(variant.get("amount") or 0)
                        variant_unit = variant.get("unit")
                        if variant_unit:
                            quantity = st.session_state.booking.get("selected_service_quantities", {}).get(service_id)
                            if quantity:
                                subtotal += variant_amount * int(quantity)
                            else:
                                variable_notes.append(
                                    f"{service.get('name')} ({variant.get('name')}): quantity required."
                                )
                        else:
                            subtotal += variant_amount
                else:
                    variable_notes.append(f"{service.get('name')}: variant/option required.")
            else:
                variable_notes.append(f"{service.get('name')}: {display}")
            continue

        price_value = service.get("price")
        if isinstance(price_value, str):
            k_value = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[kK]\s*", price_value)
            if k_value:
                subtotal += int(float(k_value.group(1)) * 1000)
                continue
        variable_notes.append(f"{service.get('name')}: {price_value or 'Price not listed'}")

    return subtotal, variable_notes


def calculate_cart_pricing(services: list[dict]) -> dict:
    subtotal, variable_notes = calculate_known_subtotal(services)
    return tool_result(
        True,
        "Calculated cart pricing.",
        {
            "known_total": subtotal,
            "variable_notes": variable_notes,
        },
    )


def get_cart_state(services: list[dict]) -> dict:
    booking = st.session_state.booking
    selected_display = [get_service_display_name(service_id, services) for service_id in booking.get("selected_services", [])]
    pricing_result = calculate_cart_pricing(services)
    return tool_result(
        True,
        "Fetched cart state.",
        {
            "selected_services": booking.get("selected_services", []),
            "selected_services_display": selected_display,
            "selected_service_variants": booking.get("selected_service_variants", {}),
            "selected_service_quantities": booking.get("selected_service_quantities", {}),
            "pricing": pricing_result.get("data", {}),
            "status": booking.get("status"),
            "saved": booking.get("saved", False),
        },
    )


def format_services_for_prompt(services: list[dict]) -> str:
    if not services:
        return "No specific service matched the user's latest message."

    lines = []
    for service in services:
        name = service.get("name", "Unnamed Service")
        category = service.get("category", "General")
        price = _pricing_display_for_service(service)
        description = service.get("description", "")
        safety_note = service.get("safety_note", "Suitability should be confirmed by clinic.")

        lines.append(
            (
                f"- {name} ({category})\n"
                f"  Price: {price}\n"
                f"  Description: {description}\n"
                f"  Safety note: {safety_note}"
            )
        )

    return "\n".join(lines)


def normalize_text(text: str) -> str:
    lowered = text.lower().replace("&", " and ")
    cleaned = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize(text: str) -> str:
    return normalize_text(text)


def tool_result(ok: bool, message: str, data: dict | None = None) -> dict:
    return {
        "ok": ok,
        "message": message,
        "data": data or {},
    }


def detect_language_style(user_message: str) -> str:
    if re.search(r"[\u0600-\u06FF]", user_message):
        return "urdu"
    lowered = user_message.lower()
    roman_urdu_markers = {"ki", "ka", "hai", "kya", "aur", "mein", "ke", "kr", "kar", "chahiye"}
    words = set(re.findall(r"[a-zA-Z]+", lowered))
    if words.intersection(roman_urdu_markers):
        if any(word in {"price", "book", "appointment", "details"} for word in words):
            return "mixed"
        return "roman_urdu"
    return "english"


def get_service_search_terms(service: dict) -> list[str]:
    terms: list[str] = []
    terms.append(normalize_text(str(service.get("name", ""))))
    terms.append(normalize_text(str(service.get("id", "")).replace("_", " ")))
    terms.append(normalize_text(str(service.get("category", ""))))

    for keyword in service.get("keywords", []):
        terms.append(normalize_text(str(keyword)))

    pricing = service.get("pricing", {})
    if isinstance(pricing, dict) and pricing.get("type") == "variants":
        for variant in pricing.get("variants", []):
            terms.append(normalize_text(str(variant.get("name", ""))))
            for keyword in variant.get("keywords", []):
                terms.append(normalize_text(str(keyword)))

    return [term for term in dict.fromkeys(terms) if term]


def _is_follow_up_message(user_message: str) -> bool:
    normalized = normalize_text(user_message)
    follow_up_patterns = [
        "how much",
        "price",
        "what about",
        "available for",
        "details",
        "procedure",
        "options",
        "yes book it",
        "book appointment",
        "for hands and feet",
    ]
    if any(pattern in normalized for pattern in follow_up_patterns):
        return True
    short_tokens = normalized.split()
    return len(short_tokens) <= 4 and any(token in {"price", "details", "options"} for token in short_tokens)


def _looks_like_yes(user_message: str) -> bool:
    normalized = _normalize(user_message)
    return normalized in {"yes", "yes please", "han", "haan", "ji", "jee", "ok", "okay"}


def _has_booking_intent(user_message: str) -> bool:
    normalized = _normalize(user_message)
    return any(term in normalized for term in BOOKING_INTENT_TERMS)


def hybrid_match_services(
    user_message: str,
    services: list[dict],
    active_service_id: str | None = None,
    limit: int = 3,
) -> list[dict]:
    normalized_message = normalize_text(user_message)
    message_words = set(normalized_message.split())
    candidates: list[dict] = []

    for service in services:
        service_id = service.get("id", "")
        service_name = normalize_text(str(service.get("name", "")))
        score = 0.0
        match_type = "fuzzy"
        reasons: list[str] = []
        explicit_parent_match = False
        exact_name_found = False
        explicit_keyword_found = False

        if service_name and service_name in normalized_message:
            score += 100
            match_type = "exact"
            reasons.append(f"Matched service name: {service.get('name')}")
            explicit_parent_match = True
            exact_name_found = True

        keywords = [normalize_text(str(keyword)) for keyword in service.get("keywords", [])]
        for keyword in keywords:
            if not keyword:
                continue
            keyword_words = keyword.split()
            if len(keyword_words) > 1 and keyword in normalized_message:
                score += 80
                if match_type != "exact":
                    match_type = "keyword"
                reasons.append(f"Matched keyword: {keyword}")
                explicit_parent_match = True
                explicit_keyword_found = True
            elif len(keyword_words) == 1 and keyword in message_words and keyword not in GENERIC_SERVICE_TERMS:
                score += 40
                if match_type != "exact":
                    match_type = "keyword"
                reasons.append(f"Matched non-generic keyword: {keyword}")
                explicit_parent_match = True
                explicit_keyword_found = True

        allow_variant_terms = explicit_parent_match or (active_service_id == service_id)
        pricing = service.get("pricing", {})
        if isinstance(pricing, dict) and pricing.get("type") == "variants" and allow_variant_terms:
            for variant in pricing.get("variants", []):
                for variant_keyword in variant.get("keywords", []):
                    vk = normalize_text(str(variant_keyword))
                    if not vk:
                        continue
                    vk_words = vk.split()
                    if len(vk_words) > 1 and vk in normalized_message:
                        score += 25
                        reasons.append(f"Matched variant keyword: {vk}")
                    elif len(vk_words) == 1 and vk in message_words and vk not in GENERIC_SERVICE_TERMS:
                        score += 15
                        reasons.append(f"Matched variant token: {vk}")

        search_terms = get_service_search_terms(service)
        fuzzy_best = 0.0
        fuzzy_term = ""
        for term in search_terms:
            term_words = term.split()
            if len(term_words) == 1 and term in GENERIC_SERVICE_TERMS:
                continue
            if isinstance(pricing, dict) and pricing.get("type") == "variants" and not allow_variant_terms:
                if any(term == normalize_text(str(vk)) for variant in pricing.get("variants", []) for vk in variant.get("keywords", [])):
                    continue
            term_score = float(fuzz.token_set_ratio(normalized_message, term))
            if term_score > fuzzy_best:
                fuzzy_best = term_score
                fuzzy_term = term

        if fuzzy_best >= 85:
            score += fuzzy_best * 0.6
            if match_type not in {"exact", "keyword"}:
                match_type = "fuzzy"
            reasons.append(f"High fuzzy match with: {fuzzy_term}")
        elif 70 <= fuzzy_best < 85:
            score += fuzzy_best * 0.3
            if match_type not in {"exact", "keyword"}:
                match_type = "fuzzy"
            reasons.append(f"Moderate fuzzy match with: {fuzzy_term}")

        if score > 0:
            candidates.append(
                {
                    "service": service,
                    "score": int(round(score)),
                    "match_type": match_type,
                    "reason": "; ".join(dict.fromkeys(reasons)) if reasons else "No explicit reason",
                    "exact_name_found": exact_name_found,
                    "explicit_keyword_found": explicit_keyword_found,
                }
            )

    if active_service_id and _is_follow_up_message(user_message):
        active_service = get_service_by_id(active_service_id, services)
        if active_service:
            existing = next((candidate for candidate in candidates if candidate["service"].get("id") == active_service_id), None)
            if existing:
                if existing["score"] < 75:
                    existing["score"] = 75
                    existing["match_type"] = "active_context"
                    existing["reason"] = "Active service carried by follow-up context"
            else:
                candidates.append(
                    {
                        "service": active_service,
                        "score": 75,
                        "match_type": "active_context",
                        "reason": "Active service carried by follow-up context",
                    }
                )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:limit]


def find_matching_services(
    user_message: str,
    services: list[dict],
    limit: int = 3,
    active_service_id: str | None = None,
) -> list[dict]:
    candidates = hybrid_match_services(user_message, services, active_service_id=active_service_id, limit=limit)
    return [candidate["service"] for candidate in candidates]


def match_services(
    query: str,
    services: list[dict],
    active_service_id: str | None = None,
    limit: int = 3,
) -> dict:
    candidates = hybrid_match_services(query, services, active_service_id=active_service_id, limit=limit)
    top = candidates[0] if candidates else None
    second = candidates[1] if len(candidates) > 1 else None
    ambiguous = bool(
        top
        and second
        and top["score"] >= 50
        and second["score"] >= 50
        and abs(top["score"] - second["score"]) < 15
    )
    payload = []
    for candidate in candidates:
        service = candidate["service"]
        payload.append(
            {
                "service_id": service.get("id"),
                "name": service.get("name"),
                "score": candidate.get("score"),
                "match_type": candidate.get("match_type"),
                "reason": candidate.get("reason"),
                "variants_detected": extract_service_variants(query, service),
            }
        )
    return tool_result(
        True,
        "Matched service candidates.",
        {
            "query": query,
            "active_service_id": active_service_id,
            "ambiguous": ambiguous,
            "candidates": payload,
        },
    )


def get_service_details(service_id: str, services: list[dict]) -> dict | None:
    service = get_service_by_id(service_id, services)
    if not service:
        return None
    return tool_result(True, "Service found.", {"service": service})


def get_service_price(
    service_id: str,
    services: list[dict],
    variants: list[str] | None = None,
    quantity: int | None = None,
) -> dict:
    service = get_service_by_id(service_id, services)
    if not service:
        return tool_result(False, "Service not found.", {})

    pricing = service.get("pricing", {})
    if not isinstance(pricing, dict):
        return tool_result(False, "Pricing is missing.", {})

    pricing_type = pricing.get("type")
    items = []
    variable_notes = []
    known_total: int | None = None

    if pricing_type == "fixed":
        amount = int(pricing.get("amount") or 0)
        known_total = amount
        items.append({"name": service.get("name"), "amount": amount, "display": pricing.get("display", str(amount))})
    elif pricing_type == "range":
        variable_notes.append(f"{service.get('name')}: {pricing.get('display', 'Range price')}")
    elif pricing_type == "starting_from":
        variable_notes.append(f"{service.get('name')}: {pricing.get('display', 'Starting from')} (minimum)")
    elif pricing_type == "consultation_required":
        variable_notes.append(f"{service.get('name')}: consultation required.")
    elif pricing_type == "per_unit":
        if quantity:
            amount = int(pricing.get("amount") or 0)
            known_total = amount * int(quantity)
            items.append(
                {
                    "name": service.get("name"),
                    "amount": known_total,
                    "display": f"{pricing.get('display')} x {quantity}",
                }
            )
        else:
            variable_notes.append(f"{service.get('name')}: quantity required ({pricing.get('display')}).")
    elif pricing_type == "variants":
        variant_map = {variant.get("id"): variant for variant in pricing.get("variants", [])}
        selected_variants = variants or []
        if selected_variants:
            total = 0
            for variant_id in selected_variants:
                variant = variant_map.get(variant_id)
                if not variant:
                    continue
                amount = int(variant.get("amount") or 0)
                variant_qty = int(quantity) if quantity and variant.get("unit") else 1
                total += amount * variant_qty
                items.append(
                    {
                        "name": variant.get("name", variant_id),
                        "amount": amount * variant_qty,
                        "display": variant.get("display", str(amount)),
                    }
                )
            known_total = total if items else None
        else:
            variable_notes.append(f"{service.get('name')}: option/area is required.")
            items = [
                {"name": variant.get("name"), "amount": variant.get("amount"), "display": variant.get("display")}
                for variant in pricing.get("variants", [])
            ]
    else:
        variable_notes.append(f"{service.get('name')}: pricing unavailable.")

    return tool_result(
        True,
        "Price calculated.",
        {
            "pricing_type": pricing_type,
            "known_total": known_total,
            "items": items,
            "variable_notes": variable_notes,
        },
    )


def merge_service_ids(existing_service_ids: list[str], new_service_ids: list[str]) -> list[str]:
    merged = list(existing_service_ids)
    existing = set(existing_service_ids)
    for service_id in new_service_ids:
        if service_id not in existing:
            merged.append(service_id)
            existing.add(service_id)
    return merged


def extract_lead_details(user_message: str) -> dict:
    details: dict = {}
    normalized = _normalize(user_message)
    parts = [part.strip() for part in user_message.split(",") if part.strip()]

    phone_pattern = re.compile(r"(?:\+?\d[\d\-\s]{8,}\d)")
    phone_idx = None
    for idx, part in enumerate(parts):
        match = phone_pattern.search(part)
        if match:
            details["phone"] = re.sub(r"\s+", "", match.group(0))
            phone_idx = idx
            break

    if phone_idx is not None and phone_idx > 0:
        details["name"] = parts[phone_idx - 1].strip(" .")

    if "name" not in details:
        name_match = re.search(r"(?:my name is|name is|i am|i'm)\s+([a-zA-Z][a-zA-Z\s]{1,50})", user_message, re.I)
        if name_match:
            details["name"] = name_match.group(1).strip(" .,!?:;")

    date_match = re.search(
        r"(\b\d{1,2}(?:st|nd|rd|th)?\s+[a-zA-Z]+\b|\b\d{1,2}[\/\-.]\d{1,2}(?:[\/\-.]\d{2,4})?\b|\btoday\b|\btomorrow\b|\bnext\s+\w+\b)",
        normalized,
    )
    if date_match:
        details["preferred_date"] = date_match.group(1)

    time_match = re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", normalized)
    if time_match:
        details["preferred_time"] = time_match.group(0)

    if any(term in normalized for term in ["no doctor preference", "no preference", "any doctor", "no preferred doctor"]):
        details["doctor_preference"] = "No preference"
    else:
        doctor_match = re.search(r"dr\.?\s+[a-zA-Z]+(?:\s+[a-zA-Z]+)?", user_message, flags=re.IGNORECASE)
        if doctor_match:
            details["doctor_preference"] = doctor_match.group(0).strip()

    reason_match = re.search(r"(?:reason|issue|problem)\s*[:\-]\s*(.+)$", user_message, flags=re.IGNORECASE)
    if reason_match:
        details["reason"] = reason_match.group(1).strip()
    return details


def extract_appointment_details(user_message: str) -> dict:
    return tool_result(True, "Appointment details extracted.", extract_lead_details(user_message))


def update_appointment_details(details: dict) -> dict:
    booking = st.session_state.booking
    lead = booking.get("lead", {})
    for key, value in details.items():
        if value:
            lead[key] = value
    booking["lead"] = lead
    return tool_result(True, "Appointment details updated.", {"lead": lead})


def get_missing_appointment_fields() -> list[str]:
    lead = st.session_state.booking.get("lead", {})
    required = ["name", "phone", "preferred_date", "preferred_time"]
    return [field for field in required if not lead.get(field)]


def update_booking_state_from_message(booking: dict, user_message: str) -> list[dict]:
    normalized = _normalize(user_message)
    pending = booking.get("pending_confirmation")

    if _looks_like_yes(user_message):
        if pending and pending.get("type") == "add_services":
            for service_id in pending.get("service_ids", []):
                add_service_to_cart(service_id, SERVICES)
            booking["pending_confirmation"] = None
        elif not pending:
            booking.setdefault("service_notes", {}).setdefault("_general", []).append(
                "User said yes without pending confirmation."
            )
        return []

    service_candidates = hybrid_match_services(
        user_message,
        SERVICES,
        active_service_id=booking.get("active_service"),
        limit=3,
    )
    st.session_state.last_service_match_debug = {
        "user_message": user_message,
        "candidates": [
            {
                "service_id": candidate["service"].get("id"),
                "service_name": candidate["service"].get("name"),
                "score": candidate["score"],
                "match_type": candidate["match_type"],
                "reason": candidate["reason"],
            }
            for candidate in service_candidates
        ],
    }

    top_candidate = service_candidates[0] if service_candidates else None
    second_candidate = service_candidates[1] if len(service_candidates) > 1 else None
    ambiguous = (
        top_candidate
        and second_candidate
        and top_candidate["score"] >= 50
        and second_candidate["score"] >= 50
        and abs(top_candidate["score"] - second_candidate["score"]) < 15
    )
    if ambiguous:
        booking["pending_confirmation"] = {
            "type": "clarify_service",
            "candidates": [top_candidate["service"].get("id"), second_candidate["service"].get("id")],
        }
        lead_details = extract_lead_details(user_message)
        for key, value in lead_details.items():
            booking["lead"][key] = value
        return [candidate["service"] for candidate in service_candidates]

    if pending and pending.get("type") == "clarify_service":
        booking["pending_confirmation"] = None

    high_confidence_candidates = [
        candidate
        for candidate in service_candidates
        if (
            (candidate["score"] >= 80 and candidate["match_type"] in {"exact", "keyword", "active_context"})
            or candidate.get("exact_name_found")
            or candidate.get("explicit_keyword_found")
        )
    ]
    matched_ids = [candidate["service"].get("id") for candidate in high_confidence_candidates if candidate["service"].get("id")]

    if matched_ids:
        booking["discussed_services"] = merge_service_ids(booking.get("discussed_services", []), matched_ids)
        booking["active_service"] = matched_ids[0]
        for service_id in matched_ids:
            booking.setdefault("service_notes", {}).setdefault(service_id, [])

        active_service = get_service_by_id(booking["active_service"], SERVICES)
        if active_service:
            variant_ids = extract_service_variants(user_message, active_service)
            if variant_ids:
                current = booking.setdefault("selected_service_variants", {}).get(booking["active_service"], [])
                booking["selected_service_variants"][booking["active_service"]] = list(dict.fromkeys(current + variant_ids))

    remove_intent = any(token in normalized for token in ["remove", "delete", "cancel"])
    if remove_intent and matched_ids:
        for service_id in matched_ids:
            remove_service_from_cart(service_id, SERVICES)
        return [candidate["service"] for candidate in service_candidates]

    should_add_to_cart = _has_booking_intent(user_message) or booking.get("status") in {"collecting_details", "request_collected"}
    if should_add_to_cart:
        target_service_ids = matched_ids
        if not target_service_ids:
            if booking.get("active_service"):
                target_service_ids = [booking["active_service"]]
            elif booking.get("discussed_services"):
                target_service_ids = list(booking["discussed_services"])
            else:
                booking["pending_confirmation"] = {"type": "clarify_service", "candidates": []}
        for service_id in target_service_ids:
            service = get_service_by_id(service_id, SERVICES)
            variants = extract_service_variants(user_message, service) if service else []
            add_service_to_cart(service_id, SERVICES, variants=variants)
            if service:
                quantity = extract_service_quantity(user_message, service)
                if quantity:
                    booking.setdefault("selected_service_quantities", {})[service_id] = quantity
        if target_service_ids:
            booking["status"] = "collecting_details"

    active_service = get_service_by_id(booking.get("active_service"), SERVICES) if booking.get("active_service") else None
    if active_service:
        quantity = extract_service_quantity(user_message, active_service)
        if quantity:
            booking.setdefault("selected_service_quantities", {})[booking["active_service"]] = quantity

    lead_details = extract_lead_details(user_message)
    for key, value in lead_details.items():
        booking["lead"][key] = value

    if _has_booking_intent(user_message) and booking.get("selected_services"):
        booking["status"] = "collecting_details"

    return [candidate["service"] for candidate in service_candidates]


def can_save_booking_request(booking: dict) -> bool:
    lead = booking["lead"]
    return all(
        [
            bool(booking["selected_services"]),
            bool(lead["name"]),
            bool(lead["phone"]),
            bool(lead["preferred_date"]),
            bool(lead["preferred_time"]),
            not booking.get("saved", False),
        ]
    )


def save_booking_request(booking: dict, leads_path: Path) -> None:
    leads_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = leads_path.exists()
    fieldnames = [
        "created_at",
        "name",
        "phone",
        "selected_services",
        "selected_services_display",
        "selected_service_variants",
        "selected_service_quantities",
        "service_notes",
        "preferred_date",
        "preferred_time",
        "doctor_preference",
        "known_total",
        "variable_notes",
        "status",
    ]
    lead = booking["lead"]
    pricing_result = calculate_cart_pricing(SERVICES).get("data", {})
    selected_display = [get_service_display_name(service_id, SERVICES) for service_id in booking.get("selected_services", [])]

    with leads_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "name": lead["name"],
                "phone": lead["phone"],
                "created_at": datetime.utcnow().isoformat(),
                "selected_services": json.dumps(booking.get("selected_services", [])),
                "selected_services_display": json.dumps(selected_display, ensure_ascii=False),
                "selected_service_variants": json.dumps(booking.get("selected_service_variants", {}), ensure_ascii=False),
                "selected_service_quantities": json.dumps(booking.get("selected_service_quantities", {}), ensure_ascii=False),
                "service_notes": json.dumps(booking.get("service_notes", {}), ensure_ascii=False),
                "preferred_date": lead["preferred_date"],
                "preferred_time": lead["preferred_time"],
                "doctor_preference": lead.get("doctor_preference") or "",
                "known_total": pricing_result.get("known_total"),
                "variable_notes": json.dumps(pricing_result.get("variable_notes", []), ensure_ascii=False),
                "status": "request_collected",
            }
        )


def maybe_save_lead(booking: dict) -> bool:
    if not can_save_booking_request(booking):
        return False
    save_booking_request(booking, LEADS_PATH)
    booking["status"] = "request_collected"
    booking["saved"] = True
    return True


def save_appointment_request(services: list[dict]) -> dict:
    booking = st.session_state.booking
    missing_fields = get_missing_appointment_fields()
    if not booking.get("selected_services"):
        return tool_result(False, "Cannot save yet: no selected services.", {})
    if missing_fields:
        return tool_result(False, "Cannot save yet: missing appointment fields.", {"missing_fields": missing_fields})
    if booking.get("saved"):
        return tool_result(True, "Appointment request already saved.", {"saved": True, "status": booking.get("status")})

    save_booking_request(booking, LEADS_PATH)
    booking["saved"] = True
    booking["status"] = "request_collected"
    return tool_result(
        True,
        "Appointment request saved and pending clinic confirmation.",
        {
            "saved": True,
            "status": "request_collected",
        },
    )


def format_booking_state_for_prompt(booking: dict) -> str:
    selected_names = [get_service_display_name(service_id, SERVICES) for service_id in booking["selected_services"]]
    selected = ", ".join(selected_names) if selected_names else "None selected yet"
    discussed_names = [get_service_display_name(service_id, SERVICES) for service_id in booking.get("discussed_services", [])]
    selected_variants = booking.get("selected_service_variants", {})
    variant_lines = []
    for service_id, variant_ids in selected_variants.items():
        variant_names = [variant.get("name", variant_id) for variant_id in variant_ids for variant in get_selected_variant_objects(service_id, SERVICES) if variant.get("id") == variant_id]
        if variant_names:
            variant_lines.append(f"{get_service_display_name(service_id, SERVICES)}: {', '.join(variant_names)}")
    lead = booking["lead"]
    return (
        f"Booking status: {booking['status']}\n"
        f"Selected services: {selected}\n"
        f"Selected variants: {'; '.join(variant_lines) if variant_lines else 'None'}\n"
        f"Discussed services: {', '.join(discussed_names) if discussed_names else 'None'}\n"
        f"Active service: {get_service_display_name(booking.get('active_service'), SERVICES) if booking.get('active_service') else 'None'}\n"
        f"Name: {lead['name'] or 'missing'}\n"
        f"Phone: {lead['phone'] or 'missing'}\n"
        f"Preferred date: {lead['preferred_date'] or 'missing'}\n"
        f"Preferred time: {lead['preferred_time'] or 'missing'}\n"
        f"Preferred doctor: {lead.get('doctor_preference') or 'not provided'}\n"
        f"Reason: {lead.get('reason') or 'not provided'}\n"
        f"Pending confirmation: {booking.get('pending_confirmation') or 'None'}\n"
        f"Saved: {'Yes' if booking.get('saved') else 'No'}"
    )


def format_service_candidates_for_prompt(service_candidates: list[dict]) -> str:
    if not service_candidates:
        return "No candidates found for this message."

    lines = []
    for candidate in service_candidates:
        service = candidate["service"]
        variants_text = ""
        pricing = service.get("pricing", {})
        if isinstance(pricing, dict) and pricing.get("type") == "variants":
            variant_names = [variant.get("name") for variant in pricing.get("variants", []) if variant.get("name")]
            if variant_names:
                variants_text = f"\n  Variants: {', '.join(variant_names[:6])}"
        lines.append(
            (
                f"- {service.get('name')} ({service.get('category', 'General')})\n"
                f"  Price: {_pricing_display_for_service(service)}\n"
                f"{variants_text}"
                f"  Match type: {candidate.get('match_type')}\n"
                f"  Match score: {candidate.get('score')}\n"
                f"  Match reason: {candidate.get('reason')}"
            )
        )
    return "\n".join(lines)


def render_cart_sidebar(services: list[dict]) -> None:
    booking = st.session_state.booking
    lead = booking.get("lead", {})

    with st.sidebar:
        st.header("Appointment Cart")

        st.subheader("Active service")
        active_service = booking.get("active_service")
        st.write(get_service_display_name(active_service, services) if active_service else "None")

        st.subheader("Selected services")
        selected_ids = booking.get("selected_services", [])
        if selected_ids:
            for service_id in selected_ids:
                service = get_service_by_id(service_id, services)
                service_name = get_service_display_name(service_id, services)
                price_display = _pricing_display_for_service(service) if service else "Price not listed"
                st.write(service_name)
                selected_variants = get_selected_variant_objects(service_id, services)
                if selected_variants:
                    for variant in selected_variants:
                        st.write(f"- {variant.get('name', variant.get('id'))}: {variant.get('display', 'Price not listed')}")
                else:
                    st.write(f"- {price_display}")
                quantity = booking.get("selected_service_quantities", {}).get(service_id)
                if quantity:
                    st.caption(f"Quantity: {quantity}")
                notes = booking.get("service_notes", {}).get(service_id, [])
                for note in notes:
                    st.caption(f"Note: {note}")
                if service and service.get("data_quality_note"):
                    st.caption(f"Data quality note: {service.get('data_quality_note')}")
        else:
            st.write("No services selected yet.")

        st.subheader("Discussed services")
        discussed_ids = booking.get("discussed_services", [])
        if discussed_ids:
            for service_id in discussed_ids:
                st.write(f"- {get_service_display_name(service_id, services)}")
        else:
            st.write("No services discussed yet.")

        st.subheader("Pricing")
        subtotal, variable_notes = calculate_known_subtotal(services)
        st.write(f"Known subtotal: PKR {subtotal:,}")
        if variable_notes:
            st.caption("Variable or unknown pricing:")
            for note in variable_notes:
                st.write(f"- {note}")

        st.subheader("Lead details")
        st.write(f"Name: {lead.get('name') or 'Not provided'}")
        st.write(f"Phone: {lead.get('phone') or 'Not provided'}")
        st.write(f"Preferred date: {lead.get('preferred_date') or 'Not provided'}")
        st.write(f"Preferred time: {lead.get('preferred_time') or 'Not provided'}")
        st.write(f"Doctor preference: {lead.get('doctor_preference') or 'Not provided'}")

        st.subheader("Status")
        st.write(f"Booking status: {booking.get('status', 'not_started')}")
        st.write(f"Saved: {'Yes' if booking.get('saved') else 'No'}")

        if st.button("Clear selected services", use_container_width=True):
            booking["selected_services"] = []
            booking["selected_service_variants"] = {}
            booking["selected_service_quantities"] = {}
            booking["saved"] = False
            booking["status"] = "not_started"
            st.rerun()

        if st.button("Clear discussed services", use_container_width=True):
            booking["discussed_services"] = []
            booking["active_service"] = None
            st.rerun()

        if st.button("Reset full booking", use_container_width=True):
            st.session_state.booking = get_initial_booking_state()
            st.rerun()

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        with st.expander("Service Match Debug"):
            debug = st.session_state.get("last_service_match_debug", {})
            st.write(f"Latest user message: {debug.get('user_message', 'N/A')}")
            for candidate in debug.get("candidates", []):
                st.write(
                    f"- {candidate.get('service_name')} "
                    f"(score {candidate.get('score')}, {candidate.get('match_type')})"
                )
                st.caption(candidate.get("reason"))

        with st.expander("Tool Debug"):
            tool_debug = st.session_state.get("last_tool_results", {})
            if not tool_debug:
                st.write("No tool results yet.")
            else:
                st.write(f"Intent: {tool_debug.get('intent')}")
                st.write("Matched candidates:")
                for candidate in tool_debug.get("match_services", {}).get("data", {}).get("candidates", []):
                    st.write(f"- {candidate.get('name')} ({candidate.get('score')}, {candidate.get('match_type')})")
                st.write("Cart actions:")
                for action in tool_debug.get("cart_actions", []):
                    st.write(f"- {action.get('message')}")
                st.write("Appointment extraction:")
                st.write(tool_debug.get("appointment_extraction", {}).get("data", {}))
                st.write("Save result:")
                st.write(tool_debug.get("save_result", {}))


def format_tool_result_for_prompt(tool_results: dict) -> str:
    return json.dumps(tool_results, ensure_ascii=False, indent=2)


def build_response_context(
    user_message: str,
    tool_results: dict,
    services: list[dict],
) -> str:
    match_data = tool_results.get("match_services", {}).get("data", {})
    candidate_services = []
    for candidate in match_data.get("candidates", []):
        service = get_service_by_id(candidate.get("service_id"), services)
        if service:
            candidate_services.append(service)
    services_context = format_services_for_prompt(candidate_services)
    cart_state = get_cart_state(services).get("data", {})
    return (
        f"Latest language style: {tool_results.get('language_style', 'english')}\n\n"
        f"Tool results:\n{format_tool_result_for_prompt(tool_results)}\n\n"
        f"Relevant services:\n{services_context}\n\n"
        f"Cart state:\n{json.dumps(cart_state, ensure_ascii=False, indent=2)}"
    )


def _detect_intent(user_message: str) -> str:
    normalized = normalize_text(user_message)
    if any(token in normalized for token in ["remove", "delete", "cancel"]):
        return "remove_service"
    if any(token in normalized for token in ["clear cart", "reset cart"]):
        return "clear_cart"
    if any(token in normalized for token in ["book", "appointment", "schedule", "visit"]):
        return "booking"
    if any(token in normalized for token in ["price", "cost", "how much", "total"]):
        return "price"
    if any(token in normalized for token in ["add", "include"]):
        return "add_service"
    if re.search(r"\d", normalized) and any(token in normalized for token in ["am", "pm", "doctor", "preference"]):
        return "appointment_details"
    return "info"


def process_user_message(user_message: str, services: list[dict]) -> dict:
    booking = st.session_state.booking
    language_style = detect_language_style(user_message)
    intent = _detect_intent(user_message)
    if _looks_like_yes(user_message) and booking.get("pending_confirmation"):
        pending = booking.get("pending_confirmation")
        if pending.get("type") == "add_services":
            actions = [add_service_to_cart(service_id, services) for service_id in pending.get("service_ids", [])]
            booking["pending_confirmation"] = None
            cart_state = get_cart_state(services)
            return {
                "language_style": language_style,
                "intent": "booking",
                "match_services": tool_result(True, "Used pending confirmation action.", {"candidates": []}),
                "cart_actions": actions,
                "appointment_extraction": tool_result(True, "No extraction.", {}),
                "appointment_update": tool_result(True, "No update.", {}),
                "missing_appointment_fields": get_missing_appointment_fields(),
                "price_result": tool_result(True, "No price requested.", {}),
                "save_result": tool_result(False, "Not attempted.", {}),
                "cart_state": cart_state,
            }
    match_result = match_services(
        query=user_message,
        services=services,
        active_service_id=booking.get("active_service"),
        limit=3,
    )
    st.session_state.last_service_match_debug = {
        "user_message": user_message,
        "candidates": match_result.get("data", {}).get("candidates", []),
    }

    candidates = match_result.get("data", {}).get("candidates", [])
    ambiguous = match_result.get("data", {}).get("ambiguous", False)
    clear_candidate_ids = [
        candidate.get("service_id")
        for candidate in candidates
        if candidate.get("service_id")
        and (
            (candidate.get("score", 0) >= 80 and candidate.get("match_type") in {"exact", "keyword", "active_context"})
            or candidate.get("match_type") in {"exact", "keyword"}
        )
    ]

    if clear_candidate_ids:
        booking["discussed_services"] = merge_service_ids(booking.get("discussed_services", []), clear_candidate_ids)
        booking["active_service"] = clear_candidate_ids[0]
    elif ambiguous and len(candidates) >= 2:
        booking["pending_confirmation"] = {
            "type": "clarify_service",
            "candidates": [candidates[0].get("service_id"), candidates[1].get("service_id")],
        }

    cart_actions = []
    if intent == "clear_cart":
        cart_actions.append(clear_cart())
    elif not ambiguous:
        target_ids = clear_candidate_ids
        if intent == "booking" and not target_ids:
            if booking.get("active_service"):
                target_ids = [booking["active_service"]]
            elif booking.get("discussed_services"):
                target_ids = list(booking["discussed_services"])

        if intent in {"add_service", "booking"} and target_ids:
            for service_id in target_ids:
                service = get_service_by_id(service_id, services)
                variants = extract_service_variants(user_message, service) if service else []
                quantity = extract_service_quantity(user_message, service) if service else None
                cart_actions.append(add_service_to_cart(service_id, services, variants=variants, quantity=quantity))
        elif intent == "remove_service" and target_ids:
            for service_id in target_ids:
                cart_actions.append(remove_service_from_cart(service_id, services))

    appointment_extraction = extract_appointment_details(user_message)
    update_result = update_appointment_details(appointment_extraction.get("data", {}))
    missing_fields = get_missing_appointment_fields()

    save_result = tool_result(False, "Not attempted.", {})
    if booking.get("selected_services") and not missing_fields:
        save_result = save_appointment_request(services)

    price_result = tool_result(True, "No price requested.", {})
    active_for_price = booking.get("active_service") or (clear_candidate_ids[0] if clear_candidate_ids else None)
    if intent == "price" and active_for_price:
        service = get_service_by_id(active_for_price, services)
        variants = extract_service_variants(user_message, service) if service else []
        variants = variants or booking.get("selected_service_variants", {}).get(active_for_price, [])
        quantity = booking.get("selected_service_quantities", {}).get(active_for_price)
        price_result = get_service_price(active_for_price, services, variants=variants, quantity=quantity)

    cart_state = get_cart_state(services)

    return {
        "language_style": language_style,
        "intent": intent,
        "match_services": match_result,
        "cart_actions": cart_actions,
        "appointment_extraction": appointment_extraction,
        "appointment_update": update_result,
        "missing_appointment_fields": missing_fields,
        "price_result": price_result,
        "save_result": save_result,
        "cart_state": cart_state,
    }


def build_system_prompt(tool_results: dict, booking: dict, services: list[dict]) -> str:
    base_prompt = load_text_file(PROMPT_PATH) if PROMPT_PATH.exists() else load_text_file(LEGACY_PROMPT_PATH)
    clinic_info = load_text_file(CLINIC_INFO_PATH)
    candidate_payloads = tool_results.get("match_services", {}).get("data", {}).get("candidates", [])
    service_candidates = []
    for candidate in candidate_payloads:
        service = get_service_by_id(candidate.get("service_id"), services)
        if service:
            service_candidates.append(
                {
                    "service": service,
                    "score": candidate.get("score"),
                    "match_type": candidate.get("match_type"),
                    "reason": candidate.get("reason"),
                }
            )
    matching_services = [candidate["service"] for candidate in service_candidates]
    services_context = format_services_for_prompt(matching_services)
    candidates_context = format_service_candidates_for_prompt(service_candidates)
    booking_context = format_booking_state_for_prompt(booking)
    response_context = build_response_context(tool_results.get("user_message", ""), tool_results, services)

    no_match_instruction = ""
    if not matching_services:
        no_match_instruction = (
            "\nNo direct service match was found for the latest user message. "
            "Use the clinic info for a general helpful response, and ask a brief clarifying "
            "question when the user's intent is ambiguous."
        )

    return f"""
{base_prompt}

Here is the approved clinic information you may use:

{clinic_info}

Relevant services for this user message:

{services_context}

Relevant service candidates:

{candidates_context}

Deterministic tool context:

{response_context}

Current booking state (internal):

{booking_context}

Rules for booking context:
- If the user says "both", "these", "total cost", or "my appointment", treat it as referring to selected services unless they clearly specify otherwise.
- If a new service is mentioned while booking is in progress, keep previous selected services and add the new one(s).
- If user says "yes" and there is no pending_confirmation context, ask what they want to confirm instead of adding services.
- If candidates are ambiguous, ask a clarification question.
- Do not mention match scores to the user.
- Do not invent services outside candidates or cart state.
- Never say an appointment is confirmed.
- Never say details were forwarded to clinic because there is no forwarding integration in this app.
- If saved=true, say the appointment request is saved and pending clinic confirmation.
- If saved=false, say details are collected in chat so far and ask only for missing fields when user intends booking.
- Do not push booking after informational answers. Mention booking only if user asks for appointment/availability/timing/visit intent.
- Do not upsell or suggest unrelated services unless user asks for alternatives.

Only rely on the relevant services section above for service-specific details in this turn.{no_match_instruction}
""".strip()


SERVICES = load_services(SERVICES_PATH)


# ----------------------------
# LLM response function
# ----------------------------

def get_bot_response(messages: list[dict], tool_results: dict, services: list[dict]) -> str:
    booking = st.session_state.booking
    system_prompt = build_system_prompt(tool_results, booking, services)

    input_messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]

    for message in messages:
        input_messages.append(
            {
                "role": message["role"],
                "content": message["content"],
            }
        )

    response = client.responses.create(
        model=MODEL,
        input=input_messages,
    )

    return response.output_text


# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(
    page_title="Elara Chatbot MVP",
    page_icon="💬",
    layout="centered",
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "booking" not in st.session_state:
    st.session_state.booking = get_initial_booking_state()
if "last_tool_results" not in st.session_state:
    st.session_state.last_tool_results = {}
st.session_state.booking = normalize_booking_state(st.session_state.booking)

services = SERVICES
# Sidebar is intentionally always visible for debugging and validating appointment/cart state.
render_cart_sidebar(services)

with st.sidebar:
    st.divider()
    st.header("Settings")
    st.write(f"Model: `{MODEL}`")
    with st.expander("View system prompt"):
        st.text(build_system_prompt({}, st.session_state.get("booking", get_initial_booking_state()), SERVICES))

st.title("Elara Chatbot MVP")
st.caption("Python + Streamlit chatbot prototype")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


user_message = st.chat_input("Type your message here...")


if user_message:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_message,
        }
    )

    with st.chat_message("user"):
        st.write(user_message)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                booking = st.session_state.booking
                tool_results = process_user_message(user_message, SERVICES)
                tool_results["user_message"] = user_message
                st.session_state.last_tool_results = tool_results
                if _looks_like_yes(user_message) and not booking.get("pending_confirmation"):
                    assistant_response = "Sure - what would you like me to confirm or add?"
                else:
                    assistant_response = get_bot_response(st.session_state.messages, tool_results, SERVICES)
            except Exception as error:
                assistant_response = f"Sorry, something went wrong: {error}"

            st.write(assistant_response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": assistant_response,
        }
    )