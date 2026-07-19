"""
Waqi risk engine.

Replaces the decoupled personal-score model. Personal vulnerability now acts
as a THRESHOLD SHIFT against the environmental heat load, which is how
occupational heat standards actually work: the same conditions are unsafe at
different points for different people.

    exceedance = WBGT - adjusted_threshold
    tier       = f(exceedance)

-------------------------------------------------------------------------
VERIFY BEFORE SUBMITTING -- do not trust these constants from memory.
-------------------------------------------------------------------------
Every value marked [VERIFY] must be checked against a primary source and
cited in your write-up. Getting a coefficient wrong here produces plausible
numbers that are silently wrong, which is the worst failure mode for this
kind of tool.

  1. Stull (2011), "Wet-Bulb Temperature from Relative Humidity and Air
     Temperature", J. Appl. Meteor. Climatol. -- the psychrometric
     wet-bulb approximation below. Valid roughly 5-99% RH, -20 to +50 C.
  2. ISO 7243 / NIOSH Criteria for a Recommended Standard: Occupational
     Exposure to Heat and Hot Environments -- WBGT threshold tables by
     metabolic rate and acclimatization state.
  3. Check whether the `pythermalcomfort` package already implements WBGT
     and globe temperature. If it does, use it instead of this file and
     spend the saved time on the eval harness.

The globe-temperature estimate below is the weakest link: a proper
Liljegren solar-load model is considerably more involved. Either source a
published simplified formula and cite it, or state plainly in your
write-up that you use a simplified radiant estimate and name the
limitation. Do NOT present it as Liljegren.
"""

from dataclasses import dataclass, field
from typing import Literal

Activity = Literal["rest", "tawaf", "sai", "walking_transit", "worker_shift"]
Tier = Literal["low", "moderate", "high", "extreme"]


# --- Environmental layer ---------------------------------------------------

def wet_bulb_stull(temp_c: float, rh_pct: float) -> float:
    """Natural wet-bulb approximation. [VERIFY] against Stull (2011)."""
    import math
    t, rh = temp_c, rh_pct
    return (
        t * math.atan(0.151977 * (rh + 8.313659) ** 0.5)
        + math.atan(t + rh)
        - math.atan(rh - 1.676331)
        + 0.00391838 * rh ** 1.5 * math.atan(0.023101 * rh)
        - 4.686035
    )


def globe_temp_estimate(temp_c: float, solar_wm2: float, wind_ms: float) -> float:
    """
    Simplified globe temperature. [VERIFY] -- see module docstring.
    Radiant gain rises with solar load and falls with convective cooling.
    """
    wind = max(wind_ms, 0.5)          # avoid divide-by-zero in still air
    return temp_c + (1.6 * solar_wm2 / 1000.0) * (2.5 / wind) ** 0.3


def wbgt_outdoor(temp_c: float, rh_pct: float, solar_wm2: float,
                 wind_ms: float) -> float:
    """Outdoor WBGT with solar load: 0.7*Tnwb + 0.2*Tg + 0.1*Ta."""
    tnwb = wet_bulb_stull(temp_c, rh_pct)
    tg = globe_temp_estimate(temp_c, solar_wm2, wind_ms)
    return 0.7 * tnwb + 0.2 * tg + 0.1 * temp_c


# --- Personal layer --------------------------------------------------------

# Metabolic class per ritual. Arafat is LIGHT work but very long duration --
# duration is handled separately, not by inflating the work rate.
ACTIVITY_WORK_RATE = {
    "rest": "light",
    "tawaf": "moderate",
    "sai": "moderate",
    "walking_transit": "moderate",
    "worker_shift": "moderate",
}

# [VERIFY] ISO 7243 / NIOSH. Acclimatized thresholds; unacclimatized is lower.
BASE_THRESHOLD_C = {
    "light": 30.0,
    "moderate": 28.0,
    "heavy": 26.0,
}

UNACCLIMATIZED_PENALTY_C = 2.5          # [VERIFY] ISO 7243

# Drugs that impair thermoregulation. Each reduces the safe threshold.
# Mechanisms are real; the magnitudes are engineering judgement -- say so.
MEDICATION_PENALTY_C = {
    "diuretic": 1.5,          # reduced plasma volume
    "beta_blocker": 1.0,      # blunted cardiac output response
    "anticholinergic": 1.5,   # impaired sweating
}

CONDITION_PENALTY_C = {
    "cardiac": 1.5,
    "renal": 1.5,
    "diabetes": 1.0,
    "respiratory": 0.5,
}


@dataclass
class Person:
    age: int
    acclimatized: bool
    conditions: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)


@dataclass
class Assessment:
    wbgt: float
    threshold: float
    exceedance: float
    tier: Tier
    reasons: list[str]


def age_penalty_c(age: int) -> tuple[float, str | None]:
    if age >= 65:
        return 2.0, "Age 65+: reduced cardiovascular reserve and sweat response"
    if age >= 50:
        return 1.0, "Age 50+: modestly reduced heat tolerance"
    if age < 12:
        return 1.5, "Child: higher surface-area-to-mass ratio"
    return 0.0, None


def assess(person: Person, activity: Activity, temp_c: float, rh_pct: float,
           solar_wm2: float, wind_ms: float) -> Assessment:
    wbgt = wbgt_outdoor(temp_c, rh_pct, solar_wm2, wind_ms)

    work_rate = ACTIVITY_WORK_RATE[activity]
    threshold = BASE_THRESHOLD_C[work_rate]
    reasons: list[str] = []

    if not person.acclimatized:
        threshold -= UNACCLIMATIZED_PENALTY_C
        reasons.append(
            "Unacclimatized: arrived recently, no heat adaptation "
            f"(threshold -{UNACCLIMATIZED_PENALTY_C} C)"
        )

    pen, note = age_penalty_c(person.age)
    if note:
        threshold -= pen
        reasons.append(note)

    for cond in person.conditions:
        if cond in CONDITION_PENALTY_C:
            threshold -= CONDITION_PENALTY_C[cond]
            reasons.append(f"Condition '{cond}' reduces heat tolerance")

    for med in person.medications:
        if med in MEDICATION_PENALTY_C:
            threshold -= MEDICATION_PENALTY_C[med]
            reasons.append(
                f"Medication class '{med}' impairs thermoregulation"
            )

    base = BASE_THRESHOLD_C[work_rate]
    threshold = max(threshold, base - 7.0)
    exceedance = wbgt - threshold

    if exceedance < -2.0:
        tier: Tier = "low"
    elif exceedance < 0.0:
        tier = "moderate"
    elif exceedance < 3.0:
        tier = "high"
    else:
        tier = "extreme"

    return Assessment(
        wbgt=round(wbgt, 1),
        threshold=round(threshold, 1),
        exceedance=round(exceedance, 1),
        tier=tier,
        reasons=reasons,
    )

def fetch_makkah_now(lat: float = 21.4225, lon: float = 39.8262) -> dict:
    """Live conditions from Open-Meteo. No API key needed."""
    import urllib.request, json
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,"
        "wind_speed_10m,shortwave_radiation"
        "&timezone=Asia%2FRiyadh"
    )
    with urllib.request.urlopen(url, timeout=10) as r:
        c = json.loads(r.read().decode())["current"]
    return dict(
        temp_c=c["temperature_2m"],
        rh_pct=c["relative_humidity_2m"],
        solar_wm2=c["shortwave_radiation"],
        wind_ms=c["wind_speed_10m"] / 3.6,   # km/h -> m/s
    )

if __name__ == "__main__":
    # Same conditions, two bodies -- this contrast is your demo.
    conditions = fetch_makkah_now()
    print("Live Makkah:", conditions)

    pilgrim = Person(
        age=68, acclimatized=False,
        conditions=["cardiac", "diabetes"],
        medications=["diuretic", "beta_blocker"],
    )
    worker = Person(age=35, acclimatized=True)

    for label, p, act in [
        ("Unacclimatized pilgrim, 68, on diuretic", pilgrim, "tawaf"),
        ("Acclimatized worker, 35, no conditions", worker, "worker_shift"),
    ]:
        a = assess(p, act, **conditions)
        print(f"\n{label}")
        print(f"  WBGT {a.wbgt} C vs threshold {a.threshold} C "
              f"-> {a.tier.upper()} (exceedance {a.exceedance:+} C)")
        for r in a.reasons:
            print(f"    - {r}")

