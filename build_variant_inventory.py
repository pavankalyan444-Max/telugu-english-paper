# build_variant_inventory.py
# Consolidates batch-1 (v3) and batch-2 (dedup) verified variants
# into a single variant inventory with connected-component clusters.
#
# Run: python build_variant_inventory.py

import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS = PROJECT_ROOT / "experiments" / "reports"

# ----------------------------------------------------------------------
# Input files (validated, passed)
# ----------------------------------------------------------------------
BATCH1 = REPORTS / "EXP003_03_20261221_175950_UTC_manual_verification_completed-v3.csv"
BATCH2 = REPORTS / "EXP003_06_20261221_183337_UTC_verification_batch2_completed-v2-dedup.csv"

for p in [BATCH1, BATCH2]:
    if not p.exists():
        raise FileNotFoundError(f"Not found: {p}")

print(f"[INFO] Batch 1: {BATCH1}")
print(f"[INFO] Batch 2: {BATCH2}")

df1 = pd.read_csv(BATCH1, dtype=str).fillna("")
df2 = pd.read_csv(BATCH2, dtype=str).fillna("")

# Tag source batch
df1["batch"] = "batch1"
df2["batch"] = "batch2"

df = pd.concat([df1, df2], ignore_index=True)
print(f"[INFO] Combined rows: {len(df)}")
print(f"[INFO] Combined unique pairs: {df['pair_id'].nunique()}")

# ----------------------------------------------------------------------
# Extract Yes rows only
# ----------------------------------------------------------------------
yes = df[df["equivalent_spelling"].str.strip() == "Yes"].copy()
print(f"[INFO] Yes rows: {len(yes)}")

# Unique Yes pairs (word_1, word_2)
yes_pairs = yes[["word_1", "word_2"]].drop_duplicates()
yes_pairs["w1"] = yes_pairs["word_1"].str.strip().str.lower()
yes_pairs["w2"] = yes_pairs["word_2"].str.strip().str.lower()
yes_pairs["pair_key"] = yes_pairs.apply(
    lambda r: tuple(sorted([r["w1"], r["w2"]])), axis=1
)
yes_pairs = yes_pairs.drop_duplicates(subset=["pair_key"]).reset_index(drop=True)

print(f"[INFO] Unique Yes pairs: {len(yes_pairs)}")

# ----------------------------------------------------------------------
# Connected components -> variant clusters
# ----------------------------------------------------------------------
parent = {}

def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[ra] = rb

for _, r in yes_pairs.iterrows():
    union(r["w1"], r["w2"])

clusters = defaultdict(set)
for w in parent:
    clusters[find(w)].add(w)

# Sort clusters by size descending, then alphabetically
cluster_list = sorted(
    [sorted(words) for words in clusters.values()],
    key=lambda c: (-len(c), c[0])
)

# Assign cluster IDs
cluster_rows = []
for cid, words in enumerate(cluster_list, start=1):
    for w in words:
        cluster_rows.append({"cluster_id": cid, "word": w})

cluster_df = pd.DataFrame(cluster_rows)
print(f"[INFO] Variant clusters: {len(cluster_list)}")
print(f"[INFO] Total words in clusters: {len(cluster_df)}")

# ----------------------------------------------------------------------
# Cluster summary: which Yes pairs belong to which cluster
# ----------------------------------------------------------------------
word_to_cluster = dict(zip(cluster_df["word"], cluster_df["cluster_id"]))

pair_rows = []
for _, r in yes_pairs.iterrows():
    pair_rows.append({
        "cluster_id": word_to_cluster.get(r["w1"], -1),
        "word_1": r["word_1"],
        "word_2": r["word_2"],
        "pair_key": str(r["pair_key"]),
    })
pair_df = pd.DataFrame(pair_rows)

# ----------------------------------------------------------------------
# Build cluster-level summary
# ----------------------------------------------------------------------
summary_rows = []
for cid, words in enumerate(cluster_list, start=1):
    n = len(words)
    pair_df_c = pair_df[pair_df["cluster_id"] == cid]
    summary_rows.append({
        "cluster_id": cid,
        "size": n,
        "words": " | ".join(words),
        "n_verified_pairs": len(pair_df_c),
        "variant_type": _classify_cluster(words) if False else "",  # placeholder
    })

summary_df = pd.DataFrame(summary_rows)

# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------
ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")

out_clusters = REPORTS / f"EXP003_08_{ts}_variant_clusters.csv"
cluster_df.to_csv(out_clusters, index=False)

out_pairs = REPORTS / f"EXP003_08_{ts}_verified_yes_pairs.csv"
pair_df.to_csv(out_pairs, index=False)

out_summary = REPORTS / f"EXP003_08_{ts}_variant_cluster_summary.csv"
summary_df.to_csv(out_summary, index=False)

meta = {
    "experiment": "EXP003_08",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "batch1_csv": str(BATCH1),
    "batch2_csv": str(BATCH2),
    "total_rows_combined": int(len(df)),
    "yes_rows": int(len(yes)),
    "unique_yes_pairs": int(len(yes_pairs)),
    "n_clusters": int(len(cluster_list)),
    "n_words_in_clusters": int(len(cluster_df)),
    "cluster_summary": [
        {"cluster_id": int(r["cluster_id"]),
         "size": int(r["size"]),
         "words": r["words"]}
        for _, r in summary_df.iterrows()
    ],
    "output_files": {
        "clusters": str(out_clusters),
        "yes_pairs": str(out_pairs),
        "summary": str(out_summary),
    },
    "note": "Connected components over verified Yes pairs. "
            "Pair 21 (antha/anta) row-level Yes rows contribute only the "
            "quantity-sense rows; quotative No rows excluded. "
            "Pair 19 (asal/asala) Uncertain excluded from clusters.",
}
out_meta = REPORTS / f"EXP003_08_{ts}_metadata.json"
out_meta.write_text(json.dumps(meta, indent=2))

print("\n" + json.dumps(meta, indent=2))
print(f"\nSaved: {out_clusters}")
print(f"Saved: {out_pairs}")
print(f"Saved: {out_summary}")
print(f"Saved: {out_meta}")