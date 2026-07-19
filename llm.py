import os, json, urllib.request

from risk_engine import Person

MODEL = "gemini-3.1-flash-lite"
URL = (f"https://generativelanguage.googleapis.com/v1beta/models/"
       f"{MODEL}:generateContent")


def ask_gemini(prompt: str) -> str:
    """Send a prompt to Gemini and return the text response."""
    key = os.environ["GEMINI_API_KEY"]
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(
        URL, data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        print(e.read().decode())
        raise
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def parse_intake(text: str) -> Person:
    """Turn free-text self-description into a structured Person profile."""
    prompt = (
        "Extract a pilgrim health profile from the text. "
        "Return ONLY JSON, no markdown, with keys: "
        "age (int), acclimatized (bool: false if arrived within ~2 weeks), "
        "conditions (list from: cardiac, renal, diabetes, respiratory), "
        "medications (list from: diuretic, beta_blocker, anticholinergic). "
        "Map drug names to classes (e.g. hydrochlorothiazide->diuretic, "
        "metoprolol->beta_blocker). Text: " + text
    )
    raw = ask_gemini(prompt).strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    d = json.loads(raw)
    return Person(
        age=d["age"],
        acclimatized=d["acclimatized"],
        conditions=d.get("conditions", []),
        medications=d.get("medications", []),
    )


if __name__ == "__main__":
    from risk_engine import assess, fetch_makkah_now

    p = parse_intake(
        "I'm 68, landed from Jakarta three days ago, "
        "I take hydrochlorothiazide and metoprolol for my heart."
    )
    print(p)

    conditions = fetch_makkah_now()
    print("Live Makkah:", conditions)

    result = assess(p, "tawaf", **conditions)
    print(f"\nWBGT {result.wbgt} C vs threshold {result.threshold} C "
          f"-> {result.tier.upper()}")
    for r in result.reasons:
        print(f"  - {r}")