"""
SoilHealth AI — utils/health_scoring.py
Post-processing utilities: label assignment, suitability text, alerts.
"""

from typing import List, Dict, Any

# ── Thresholds ────────────────────────────────────────────────────────────────
LEAD_SAFE_LIMIT_MG_KG = 10.0   # WHO / FAO guideline for agricultural soil

CROP_OPTIMAL_PH: Dict[str, tuple] = {
    "Rice":      (5.5, 6.5),
    "Wheat":     (6.0, 7.0),
    "Maize":     (5.8, 7.0),
    "Soybean":   (6.0, 7.0),
    "Cotton":    (5.8, 8.0),
    "Sugarcane": (6.0, 7.5),
}

# ── Label ─────────────────────────────────────────────────────────────────────
def score_to_label(score: float) -> str:
    if score >= 65:
        return "Good"
    elif score >= 35:
        return "Moderate"
    return "Poor"


# ── Crop Suitability ──────────────────────────────────────────────────────────
def crop_suitability_summary(
    score: float,
    crop_type: str,
    pH: float,
    OC: float,
    N: float,
    P: float,
    K: float,
) -> str:
    label = score_to_label(score)

    if label == "Good":
        base = f"Highly suitable for {crop_type}."
    elif label == "Moderate":
        base = f"Moderately suitable for {crop_type}; targeted inputs recommended."
    else:
        base = f"Low suitability for {crop_type}; significant soil improvement needed."

    notes: List[str] = []

    # pH check against crop optimum
    opt_low, opt_high = CROP_OPTIMAL_PH.get(crop_type, (6.0, 7.0))
    if pH < opt_low:
        notes.append(f"pH {pH:.1f} is below optimum ({opt_low}–{opt_high}) — consider liming")
    elif pH > opt_high:
        notes.append(f"pH {pH:.1f} is above optimum ({opt_low}–{opt_high}) — consider sulphur application")

    if OC < 0.5:
        notes.append("very low organic carbon — add compost or green manure")
    elif OC < 1.0:
        notes.append("low organic carbon — incorporate crop residues")

    if N < 150:
        notes.append("nitrogen-deficient — apply nitrogenous fertiliser")
    if P < 10:
        notes.append("phosphorus-deficient — apply DAP or SSP")
    if K < 100:
        notes.append("potassium-deficient — apply MOP")

    if notes:
        return base + " Note: " + "; ".join(notes) + "."
    return base


# ── Alerts ────────────────────────────────────────────────────────────────────
def generate_alerts(Pb: float, **kwargs) -> List[str]:
    """Return a list of safety/agronomic alert strings."""
    alerts: List[str] = []

    if Pb > LEAD_SAFE_LIMIT_MG_KG:
        alerts.append(
            f"⚠️  Lead (Pb) is {Pb:.1f} mg/kg — above the safe limit of "
            f"{LEAD_SAFE_LIMIT_MG_KG} mg/kg for long-term consumption. "
            "Caution: do not use produce for human consumption without further testing."
        )

    return alerts


# ── Master Evaluate ───────────────────────────────────────────────────────────
def evaluate(raw_score: float, inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Combine score, label, suitability, and alerts into a single response dict."""
    label       = score_to_label(raw_score)
    suitability = crop_suitability_summary(
        score=raw_score,
        crop_type=inputs["crop_type"],
        pH=inputs["pH"],
        OC=inputs["OC"],
        N=inputs["N"],
        P=inputs["P"],
        K=inputs["K"],
    )
    alerts = generate_alerts(Pb=inputs["Pb"])

    return {
        "health_score":  raw_score,
        "health_label":  label,
        "suitability":   suitability,
        "alerts":        alerts,
    }