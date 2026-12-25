
import pandas as pd
import re
import json
import itertools
from datetime import datetime, timezone
from pathlib import Path


# -------------------------------
# PROJECT PATHS
# -------------------------------

PROJECT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT / "datasets" / "splits" / "train.csv"
)

REPORT_DIR = PROJECT / "experiments" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------
# EXPERIMENT CONFIGURATION
# -------------------------------

MIN_FREQUENCY = 5
MIN_TOKEN_LENGTH = 4
TOP_N_TOKENS = 1000
MIN_SIMILARITY = 0.75

RUN_TIME = datetime.now(timezone.utc)
TIMESTAMP = RUN_TIME.strftime("%Y%m%d_%H%M%S_UTC")


# -------------------------------
# LEVENSHTEIN DISTANCE
# -------------------------------

def levenshtein_distance(a, b):

    if len(a) < len(b):
        a, b = b, a

    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):

        current = [i]

        for j, char_b in enumerate(b, start=1):

            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (
                char_a != char_b
            )

            current.append(
                min(insert, delete, substitute)
            )

        previous = current

    return previous[-1]


# -------------------------------
# LOAD TRAINING DATA
# -------------------------------

df = pd.read_csv(INPUT_FILE)

frequencies = {}

total_telugu_tokens = 0
latin_telugu_tokens = 0
excluded_non_latin = 0
alignment_errors = 0

for _, row in df.iterrows():

    words = str(row["sentence"]).split()
    tags = str(row["tags"]).split()

    if len(words) != len(tags):
        alignment_errors += 1
        continue

    for word, tag in zip(words, tags):

        if tag.lower() != "te":
            continue

        total_telugu_tokens += 1

        token = word.lower().strip()

        # Keep only tokens consisting entirely
        # of English alphabet characters.
        if not re.fullmatch(r"[a-z]+", token):
            excluded_non_latin += 1
            continue

        latin_telugu_tokens += 1

        if len(token) < MIN_TOKEN_LENGTH:
            continue

        frequencies[token] = (
            frequencies.get(token, 0) + 1
        )


# -------------------------------
# FILTER FREQUENT TOKENS
# -------------------------------

eligible = {
    token: count
    for token, count in frequencies.items()
    if count >= MIN_FREQUENCY
}

top_tokens = sorted(
    eligible.items(),
    key=lambda item: (-item[1], item[0])
)[:TOP_N_TOKENS]


# -------------------------------
# FIND CANDIDATE PAIRS
# -------------------------------

results = []

for (word1, freq1), (word2, freq2) in itertools.combinations(
    top_tokens, 2
):

    if abs(len(word1) - len(word2)) > 2:
        continue

    distance = levenshtein_distance(word1, word2)

    similarity = 1 - (
        distance / max(len(word1), len(word2))
    )

    if similarity >= MIN_SIMILARITY and distance > 0:

        results.append({
            "word_1": word1,
            "frequency_1": freq1,
            "word_2": word2,
            "frequency_2": freq2,
            "edit_distance": distance,
            "similarity": round(similarity, 4),
            "combined_frequency": freq1 + freq2,
            "manual_verification": "pending"
        })


# -------------------------------
# SAVE RESULTS
# -------------------------------

results_df = pd.DataFrame(results)

if not results_df.empty:
    results_df = results_df.sort_values(
        ["similarity", "combined_frequency"],
        ascending=[False, False]
    )

output_csv = (
    REPORT_DIR /
    f"EXP003_02_{TIMESTAMP}_spelling_candidates.csv"
)

metadata_file = (
    REPORT_DIR /
    f"EXP003_02_{TIMESTAMP}_metadata.json"
)

results_df.to_csv(output_csv, index=False)

metadata = {
    "experiment": "EXP003_02",
    "timestamp_utc": RUN_TIME.isoformat(),
    "input_file": str(INPUT_FILE),
    "total_sentences": len(df),
    "alignment_errors": alignment_errors,
    "total_telugu_token_occurrences": total_telugu_tokens,
    "latin_script_telugu_occurrences": latin_telugu_tokens,
    "excluded_non_latin_tokens": excluded_non_latin,
    "unique_eligible_tokens": len(eligible),
    "tokens_compared": len(top_tokens),
    "minimum_frequency": MIN_FREQUENCY,
    "minimum_token_length": MIN_TOKEN_LENGTH,
    "minimum_similarity": MIN_SIMILARITY,
    "candidate_pairs_found": len(results_df),
    "method": "Pairwise Levenshtein distance",
    "status": "Candidate discovery only; manual verification required"
}

with open(metadata_file, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)


# -------------------------------
# DISPLAY SUMMARY
# -------------------------------

print("\nEXP003 — SPELLING CANDIDATE DISCOVERY")
print("=" * 55)

print("Training sentences:", len(df))
print("Alignment errors:", alignment_errors)
print("Telugu token occurrences:", total_telugu_tokens)
print("Latin-script Telugu occurrences:", latin_telugu_tokens)
print("Excluded non-Latin occurrences:", excluded_non_latin)
print("Unique eligible tokens:", len(eligible))
print("Tokens compared:", len(top_tokens))
print("Candidate pairs:", len(results_df))

print("\nTOP 40 CANDIDATE PAIRS")

if not results_df.empty:
    print(results_df.head(40).to_string(index=False))
else:
    print("No candidate pairs found.")

print("\nFILES SAVED")
print(output_csv)
print(metadata_file)
