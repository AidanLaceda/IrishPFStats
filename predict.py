"""
predict.py
-----------
Given a LiftingCast meet URL, fetches every lifter via the public CouchDB API,
assigns them to the correct IPF weight class based on their weighed-in body
weight, looks each one up in openipf_filtered.csv, and prints a predicted
podium for every weight class / sex / equipment combination in the meet.

Usage:
    python predict.py <liftingcast_url> [--csv path/to/openipf_filtered.csv]

Example:
    python predict.py https://liftingcast.com/meets/<meetId>/results

LiftingCast document structure (confirmed by network inspection):
    Lifter docs   — have: name, gender, divisions[], bodyWeight, lot
                          NO weightClasses, NO type field
    Division docs — have: weightClasses{}, schema, scoreBy, lifts{}
                          (these define the category, not a person)
    Attempt docs  — have: liftName, lifterId, attemptNumber

Weight class assignment:
    Derived from bodyWeight against official IPF boundaries, per the user's
    request. A 54.15kg female → U57. An 82.35kg male → U83.
    If bodyWeight is absent (lifter registered but not weighed in yet) we fall
    back to the declared weight class from the division entry.

Event derivation:
    Read from the division doc's lifts field: {squat, bench, dead} → "SBD" etc.
    Looked up via divisionId from the lifter's divisions array.
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import requests
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CSV = Path(__file__).parent / "data" / "openipf_filtered.csv"
COUCHDB_BASE = "https://couchdb.liftingcast.com"

# Official IPF weight classes (upper bound, kg).
# 9999 = the open-ended top class (120+ / 84+).
IPF_WEIGHT_CLASSES = {
    "M": [59, 66, 74, 83, 93, 105, 120, 9999],
    "F": [47, 52, 57, 63, 69, 76, 84, 9999],
}

# Display names for the top open-ended class
IPF_TOP_CLASS_NAME = {
    "M": "120+",
    "F": "84+",
}


# ---------------------------------------------------------------------------
# IPF weight class assignment
# ---------------------------------------------------------------------------

def assign_ipf_weight_class(body_weight: float, sex: str) -> str:
    """
    Return the IPF weight class name for a given body weight and sex.
    e.g. assign_ipf_weight_class(54.15, "F") → "57"
         assign_ipf_weight_class(82.35, "M") → "83"
         assign_ipf_weight_class(121.0, "M") → "120+"
    """
    boundaries = IPF_WEIGHT_CLASSES.get(sex, IPF_WEIGHT_CLASSES["M"])
    for limit in boundaries:
        if body_weight <= limit:
            if limit == 9999:
                return IPF_TOP_CLASS_NAME.get(sex, "120+")
            return str(limit)
    # Heavier than all classes → top open class
    return IPF_TOP_CLASS_NAME.get(sex, "120+")


# ---------------------------------------------------------------------------
# Step 1: Fetch meet data from CouchDB
# ---------------------------------------------------------------------------

def _extract_meet_id(meet_url: str) -> str:
    parts = urlparse(meet_url).path.strip("/").split("/")
    try:
        meets_idx = parts.index("meets")
        return parts[meets_idx + 1]
    except (ValueError, IndexError):
        raise ValueError(
            f"Cannot extract meet ID from URL: {meet_url}\n"
            "Expected: https://liftingcast.com/meets/<meetId>/results"
        )


def _derive_event(lifts: dict) -> str:
    """
    Convert a LiftingCast lifts dict to an OpenIPF event string.
    {"squat": True, "bench": True, "dead": True} → "SBD"
    {"bench": True}                               → "B"
    """
    s = lifts.get("squat", False)
    b = lifts.get("bench", False)
    d = lifts.get("dead",  False)
    if s and b and d:
        return "SBD"
    if s and d:
        return "SD"
    if s and b:
        return "SB"
    if b and d:
        return "BD"
    if s:
        return "S"
    if b:
        return "B"
    if d:
        return "D"
    return "SBD"  # default if lifts field is missing


def _extract_lifters_from_docs(docs: list[dict]) -> list[dict]:
    """
    Separate the 283 documents into:
      - division_map: {divisionId → division_doc}  (docs with weightClasses + lifts)
      - lifter list                                  (docs with gender + divisions[])

    Then build a normalised lifter list with sex, body_weight, equipment, event.
    """
    # --- Pass 1: collect division/category docs ---
    division_map: dict[str, dict] = {}
    for doc in docs:
        if "weightClasses" in doc and "lifts" in doc:
            division_map[doc["_id"]] = doc

    # --- Pass 2: collect lifter docs ---
    # Lifter docs have: gender, divisions (list), lot
    # They do NOT have: weightClasses, liftName, validate_doc_update
    lifters = []
    for doc in docs:
        if "gender" not in doc:
            continue
        if "divisions" not in doc or not isinstance(doc["divisions"], list):
            continue
        if "liftName" in doc or "weightClasses" in doc:
            continue

        name = (doc.get("name") or "").strip()
        if not name:
            continue

        sex_raw = doc.get("gender", "")
        sex = "M" if sex_raw == "MALE" else "F" if sex_raw == "FEMALE" else "?"

        body_weight = doc.get("bodyWeight")  # float or None if not yet weighed in

        # Equipment: from first division entry
        divisions = doc["divisions"]
        equipment_raw = divisions[0].get("rawOrEquipped", "RAW") if divisions else "RAW"
        equipment = "Raw" if equipment_raw == "RAW" else equipment_raw.capitalize()

        # Event: look up the first non-BL division doc to get its lifts field
        # BL = bench-only blacklist category used for scoring only — skip it
        event = "SBD"
        for div_entry in divisions:
            div_id = div_entry.get("divisionId", "")
            div_doc = division_map.get(div_id)
            if div_doc and not div_doc.get("hideOnBoard", False):
                event = _derive_event(div_doc.get("lifts", {}))
                break

        # Weight class: prefer body weight → IPF assignment;
        # fall back to declared weight class name from the division doc
        if body_weight is not None and sex in ("M", "F"):
            weight_class = assign_ipf_weight_class(body_weight, sex)
        else:
            # No body weight yet — use declaredAwardsWeightClassId to look up
            # the name from the division doc's weightClasses map
            weight_class = "?"
            for div_entry in divisions:
                div_id  = div_entry.get("divisionId", "")
                wc_id   = div_entry.get("declaredAwardsWeightClassId", "")
                div_doc = division_map.get(div_id)
                if div_doc and wc_id:
                    wc_obj = div_doc.get("weightClasses", {}).get(wc_id, {})
                    weight_class = wc_obj.get("name", "?")
                    if weight_class not in ("All", ""):
                        break

        lifters.append({
            "name":         name,
            "sex":          sex,
            "weight_class": weight_class,
            "body_weight":  body_weight,
            "equipment":    equipment,
            "event":        event,
            "lot":          doc.get("lot"),
        })

    return lifters


def fetch_lifters_from_liftingcast(meet_url: str) -> list[dict]:
    meet_id = _extract_meet_id(meet_url)
    url = f"{COUCHDB_BASE}/{meet_id}_readonly/_all_docs"
    params = {"include_docs": "true", "conflicts": "true", "update_seq": "true"}

    print(f"  Meet ID : {meet_id}")
    print(f"  Fetching: {url}")

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()

    rows = resp.json().get("rows", [])
    docs = [row["doc"] for row in rows if isinstance(row.get("doc"), dict)]
    print(f"  Received {len(docs)} total documents.")

    lifters = _extract_lifters_from_docs(docs)
    print(f"  Found {len(lifters)} lifters.")
    return lifters


# ---------------------------------------------------------------------------
# Step 2: Load history and look up each lifter
# ---------------------------------------------------------------------------

def load_history(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        print(f"ERROR: CSV not found at {csv_path}. Run refresh_data.py first.")
        sys.exit(1)
    return pd.read_csv(csv_path, parse_dates=["Date"])


def normalise_name(name: str) -> str:
    """
    Lower-case, strip accents (é→e, á→a), remove non-alpha, collapse spaces.
    Also strips any OpenIPF disambiguation suffix (#1, #2, etc.)
    """
    name = name.lower().strip()
    # Strip OpenIPF #N suffix before any other processing
    name = re.sub(r"\s*#\d+\s*$", "", name)
    # Decompose accented characters (NFD) then drop combining marks
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    name = re.sub(r"[^a-z\s]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name


def best_total_for_lifter(
    history: pd.DataFrame,
    name: str,
    event: str = "SBD",
) -> dict | None:
    """
    Find the best TotalKg result for a lifter in the given event type.

    Handles the OpenIPF #N disambiguation suffix.
    We match all variants (by normalising both sides, which
    strips the suffix) and return the best total across all of them.
    Returns a result dict or None if no history is found.
    """
    norm = normalise_name(name)
    mask = history["Name"].apply(lambda n: normalise_name(str(n)) == norm)
    df = history[mask]

    if df.empty:
        return None

    if event and "Event" in df.columns:
        event_mask = df["Event"].str.upper() == event.upper()
        if event_mask.any():
            df = df[event_mask]

    df = df.dropna(subset=["TotalKg"])
    if df.empty:
        return None

    # If multiple #N variants matched, take the row with the highest total.
    # This means we predict the best-case performance across all same-name
    # lifters, which is a reasonable default when identity is ambiguous.
    best = df.loc[df["TotalKg"].idxmax()]

    # Count how many distinct #N variants contributed to the match so we can
    # surface a warning if there were multiple — the caller may want to flag it.
    raw_names = history.loc[mask, "Name"].unique()
    n_variants = len(raw_names)

    return {
        "TotalKg":         best["TotalKg"],
        "Goodlift":        best.get("Goodlift",        None),
        "Best3SquatKg":    best.get("Best3SquatKg",    None),
        "Best3BenchKg":    best.get("Best3BenchKg",    None),
        "Best3DeadliftKg": best.get("Best3DeadliftKg", None),
        "WeightClassKg":   best.get("WeightClassKg",   ""),
        "Equipment":       best.get("Equipment",       ""),
        "Date":            best.get("Date",            None),
        "n_variants":      n_variants,   # >1 means ambiguous match
        "matched_names":   list(raw_names),
    }


# ---------------------------------------------------------------------------
# Step 3: Build predictions grouped by (sex, weight_class, event)
# ---------------------------------------------------------------------------

def build_predictions(lifters: list[dict], history: pd.DataFrame) -> dict:
    results = []
    for lifter in lifters:
        name  = lifter["name"]
        sex   = lifter["sex"]
        wc    = lifter["weight_class"]
        event = lifter["event"]

        best = best_total_for_lifter(history, name, event)

        results.append({
            "name":                 name,
            "sex":                  sex,
            "weight_class":         wc,
            "body_weight":          lifter.get("body_weight"),
            "event":                event,
            "equipment":            lifter["equipment"],
            "predicted_total":      best["TotalKg"]         if best else None,
            "predicted_goodlift":   best["Goodlift"]        if best else None,
            "best_squat":           best["Best3SquatKg"]    if best else None,
            "best_bench":           best["Best3BenchKg"]    if best else None,
            "best_deadlift":        best["Best3DeadliftKg"] if best else None,
            "history_weight_class": best["WeightClassKg"]   if best else None,
            "last_comp_date":       best["Date"]            if best else None,
            "is_debut":             best is None,
            # Ambiguity: >1 means multiple #N variants matched this name
            "n_variants":           best["n_variants"]      if best else 0,
            "matched_names":        best["matched_names"]   if best else [],
        })

    groups: dict[tuple, list[dict]] = {}
    for r in results:
        key = (r["sex"], r["weight_class"], r["event"])
        groups.setdefault(key, []).append(r)

    for key in groups:
        groups[key].sort(key=lambda r: (
            1 if r["is_debut"] else 0,
            -(r["predicted_total"] or 0),
        ))

    return groups


# ---------------------------------------------------------------------------
# Step 4: Print predictions
# ---------------------------------------------------------------------------

MEDALS = {0: "🥇", 1: "🥈", 2: "🥉"}


def _fmt(val, unit="kg", decimals=1) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    return f"{val:.{decimals}f}{unit}"


def print_predictions(groups: dict) -> None:
    def sort_key(k):
        sex, wc, event = k
        sex_order = {"M": 0, "F": 1}.get(str(sex).upper(), 2)
        wc_num = float(re.sub(r"[^\d.]", "", str(wc)) or 999)
        return (sex_order, wc_num, event)

    print("\n" + "=" * 65)
    print("  MEET PREDICTION")
    print("=" * 65)

    for key in sorted(groups.keys(), key=sort_key):
        sex, wc, event = key
        lifters = groups[key]
        known  = [l for l in lifters if not l["is_debut"]]
        debuts = [l for l in lifters if     l["is_debut"]]

        sex_label = {"M": "Men", "F": "Women"}.get(str(sex).upper(), sex)
        print(f"\n{sex_label}  |  {wc}kg  |  {event}")
        print("-" * 65)

        if not lifters:
            print("  (no lifters)")
            continue

        def _print_lifter_row(lifter: dict, prefix: str) -> None:
            bw = f"  BW {_fmt(lifter['body_weight'])}" if lifter["body_weight"] else ""
            ambig = ""
            if lifter.get("n_variants", 0) > 1:
                variants = ", ".join(lifter["matched_names"])
                ambig = f"  ⚠ ambiguous ({variants})"
            if lifter["is_debut"]:
                print(f"{prefix}  {lifter['name']:<30}  ★ Debut — no history{bw}")
            else:
                date = (
                    lifter["last_comp_date"].strftime("%Y-%m-%d")
                    if pd.notna(lifter["last_comp_date"]) else "?"
                )
                print(
                    f"{prefix}  {lifter['name']:<30}"
                    f"  Total {_fmt(lifter['predicted_total']):<8}"
                    f"  GL {_fmt(lifter['predicted_goodlift']):<7}"
                    f"{bw}{ambig}"
                )
                print(
                    f"       {'':30}"
                    f"  S {_fmt(lifter['best_squat'])}"
                    f"  B {_fmt(lifter['best_bench'])}"
                    f"  D {_fmt(lifter['best_deadlift'])}"
                    f"  (best as of {date})"
                )
                if ambig:
                    print(
                        f"       {'':30}"
                        f"  Predicted from best total across all same-name variants."
                    )

        for i, lifter in enumerate(lifters[:3]):
            _print_lifter_row(lifter, prefix=f"  {MEDALS.get(i, '   ')}")

        if len(known) > 3:
            print(f"\n  Other entrants:")
            for lifter in known[3:]:
                _print_lifter_row(lifter, prefix="   ")

        if debuts:
            print(f"\n  Debuts (no OpenIPF history):")
            for lifter in debuts:
                bw = f"  BW {_fmt(lifter['body_weight'])}" if lifter["body_weight"] else ""
                print(f"    ★  {lifter['name']}{bw}")

    print("\n" + "=" * 65)
    print("  Legend: GL = Goodlift score  ★ = first recorded competition")
    print("  Weight classes assigned by IPF boundaries from weighed-in BW.")
    print("  Predictions based on each lifter's best-ever TotalKg")
    print("  in the same event type across all OpenIPF records.")
    print("=" * 65 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Predict meet podiums from a LiftingCast URL + OpenIPF history."
    )
    parser.add_argument("url", help="LiftingCast meet URL")
    parser.add_argument(
        "--csv", type=Path, default=DEFAULT_CSV,
        help=f"Path to openipf_filtered.csv (default: {DEFAULT_CSV})",
    )
    args = parser.parse_args()

    if "liftingcast.com" not in urlparse(args.url).netloc:
        print(f"WARNING: URL doesn't look like a LiftingCast URL: {args.url}")

    print(f"\nLoading OpenIPF history from {args.csv} ...")
    history = load_history(args.csv)
    print(f"  {len(history):,} records loaded.")

    print(f"\nFetching meet data from LiftingCast ...")
    lifters = fetch_lifters_from_liftingcast(args.url)

    if not lifters:
        print("\nNo lifters found. The meet may have no entries yet.")
        sys.exit(1)

    print(f"\nBuilding predictions for {len(lifters)} lifters ...")
    groups = build_predictions(lifters, history)
    print_predictions(groups)


if __name__ == "__main__":
    main()
