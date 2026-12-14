"""
tools.py - Niva's tools. Add new tools here; bot.py never needs to change.

get_drug_label(name): looks up the official drug label on openFDA (US labels)
and returns only the fields Niva needs, as clean short text.

Test on its own:
    python tools.py ibuprofen
    python tools.py metformin
"""

import asyncio
import os
import re

import httpx

OPENFDA_URL = "https://api.fda.gov/drug/label.json"
TIMEOUT_SECONDS = 5.0       # never let Niva hang for long on a slow API
MAX_CHARS_PER_FIELD = 1200  # labels are long; keep the LLM input small

# The fields you chose, in the order the LLM will read them
FIELDS = [
    "active_ingredient",
    "purpose",
    "indications_and_usage",
    "dosage_and_administration",
    "boxed_warning",          # prescription labels: the most serious warning
    "contraindications",      # prescription labels: who must not take it
    "warnings",
    "warnings_and_cautions",  # prescription labels
    "adverse_reactions",      # prescription labels: the side effects section
    "do_not_use",
    "ask_doctor",
    "ask_doctor_or_pharmacist",
    "when_using",
    "stop_use",
    "pregnancy_or_breast_feeding",
    "keep_out_of_reach_of_children",
    "storage_and_handling",
    "inactive_ingredient",
]

# openFDA is US data: some names differ from what people say in Egypt/UK
ALIASES = {
    "paracetamol": "acetaminophen",
    "panadol": "acetaminophen",
    "adol": "acetaminophen",
}

# Labels already fetched in this session: asking again is instant (no API call)
_CACHE: dict[str, dict] = {}

# Labels start each section with its own heading word; we remove it
HEADINGS = re.compile(
    r"^(active ingredients?|purpose|uses|indications and usage|"
    r"directions|dosage and administration|warnings and precautions|warnings|"
    r"adverse reactions|contraindications|other information|"
    r"inactive ingredients)\s*[:.]?\s*",
    re.IGNORECASE,
)
# Prescription labels number their sections: "6 ADVERSE REACTIONS ..." -> drop "6 "
# (only before a CAPITALS heading, so "2 tablets every 6 hours" is never touched)
SECTION_NUMBER = re.compile(r"^\d+(\.\d+)?\s+(?=[A-Z][A-Z &]{3,})")


def _clean(value) -> str:
    """openFDA gives a list of long strings -> one clean, short string."""
    text = " ".join(value) if isinstance(value, list) else str(value)
    text = re.sub(r"\s+", " ", text).strip()  # collapse spaces/newlines
    text = SECTION_NUMBER.sub("", text)
    text = HEADINGS.sub("", text)
    if len(text) > MAX_CHARS_PER_FIELD:
        text = text[:MAX_CHARS_PER_FIELD].rsplit(" ", 1)[0] + " ..."
    return text


async def _search(client: httpx.AsyncClient, field: str, name: str) -> dict | None:
    """One openFDA search. Returns the first label, or None if not found."""
    params = {
        "search": f'openfda.{field}:"{name}"',  # quotes = exact phrase
        "limit": 1,
    }
    api_key = os.getenv("OPENFDA_API_KEY")  # optional: higher daily limit
    if api_key:
        params["api_key"] = api_key

    # params= lets httpx encode spaces and quotes safely ("advil liquid gels")
    response = await client.get(OPENFDA_URL, params=params)

    if response.status_code == 404:  # openFDA says "no matches" with a 404
        return None
    response.raise_for_status()      # any other error -> handled by the caller
    results = response.json().get("results", [])
    return results[0] if results else None


async def get_drug_label(name: str) -> dict:
    """
    Look up a drug label on openFDA.

    Always returns a dict with the same shape:
        {"found": True,  "drug": ..., "brand_names": ..., "generic_names": ...,
         "source": ..., "label": {field: text, ...}}
        {"found": False, "drug": ..., "reason": "..."}
    It never raises, so Niva never goes silent because of a lookup.
    """
    query = name.strip().lower()
    query = ALIASES.get(query, query)
    if not query:
        return {"found": False, "drug": name, "reason": "No drug name was given."}

    if query in _CACHE:
        return _CACHE[query]

    try:
        # async client: the pipeline (audio, mic) keeps running while we wait.
        # Brand and generic searches run AT THE SAME TIME (not one after the
        # other) - this halves the waiting time.
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            by_brand, by_generic = await asyncio.gather(
                _search(client, "brand_name", query),
                _search(client, "generic_name", query),
            )
        label = by_brand or by_generic  # prefer the brand match ("Advil")
    except httpx.TimeoutException:
        return {"found": False, "drug": name, "reason": "The label service took too long to answer."}
    except httpx.HTTPError as e:  # no internet, DNS failure, 5xx, 429 rate limit...
        return {"found": False, "drug": name, "reason": f"The label service is unavailable ({type(e).__name__})."}
    except ValueError:            # response was not valid JSON
        return {"found": False, "drug": name, "reason": "The label service sent an unreadable answer."}

    if label is None:
        result = {"found": False, "drug": name, "reason": "No official label found for this name."}
        _CACHE[query] = result  # don't search again for a name that doesn't exist
        return result

    openfda = label.get("openfda", {})
    result = {
        "found": True,
        "drug": name,
        "brand_names": openfda.get("brand_name", [])[:3],
        "generic_names": openfda.get("generic_name", [])[:3],
        "source": "openFDA drug label (United States)",
        # only the fields that exist on this label (OTC and prescription differ)
        "label": {f: _clean(label[f]) for f in FIELDS if f in label},
        "note": "Only use what is written here. If a section is missing, the label does not list it.",
    }
    _CACHE[query] = result  # only successful/not-found results are cached, never errors
    return result


# ---------------------------------------------------------------------------
# Standalone test:  python tools.py ibuprofen
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    import sys

    drug = " ".join(sys.argv[1:]) or "ibuprofen"
    result = asyncio.run(get_drug_label(drug))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["found"]:
        print(f"\nFields found: {list(result['label'])}")
        print(f"Total characters sent to the LLM: {sum(len(v) for v in result['label'].values())}")


# ---------------------------------------------------------------------------
# LangGraph tools - what the LLM can call.
# To add a tool: write an @tool function below and add it to TOOLS.
# ---------------------------------------------------------------------------
from langchain_core.tools import tool  # noqa: E402


@tool
async def lookup_drug_label(drug_name: str) -> dict:
    """Look up the official label of a medicine (from openFDA, United States labels).

    Use this BEFORE answering anything about a specific medicine: what it is used
    for, its dose, how to take it, warnings, side effects, who should not take it,
    pregnancy or breastfeeding, or its ingredients. Never answer these from memory.

    Call it once per medicine. If the label for that medicine is already in this
    conversation, use that instead of calling again.

    Args:
        drug_name: the medicine name exactly as the user said it, brand or generic
            (for example "Panadol", "ibuprofen", "metformin").

    Returns the label sections, or found=false with a reason if it could not be found.
    """
    return await get_drug_label(drug_name)


TOOLS = [lookup_drug_label]