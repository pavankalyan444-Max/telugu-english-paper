# Telugu-English Code-Mixed Sentiment Analysis

Research project for Telugu-English code-mixed sentiment analysis, including data extraction, cleaning, variant discovery, manual verification, and baseline model training.

## Project Structure

```
telugu-English research/
├── analyze_dataset.py              # Parse raw sentiment data, check alignment, report distributions
├── train_baseline.py               # Train sklearn LogisticRegression TF-IDF baseline model
├── build_variant_inventory.py      # Connected-component clustering of verified spelling variants
├── extract_telugu_tokens.py        # Extract Telugu tokens from train split, save frequency tables
├── find_spelling_candidates.py     # Levenshtein-distance spelling variant candidate discovery
├── validate_manual_verification.py # Validate manual annotation CSV for consistency and completeness
├── audit_errors.py                 # Error analysis
├── check_conflicts.py              # Data conflict checks
├── check_duplicates.py             # Duplicate detection
├── create_clean_dataset.py         # Dataset cleaning pipeline
├── dedupe_batch2.py                # Batch 2 deduplication
├── inspect_dataset.py              # Quick dataset inspection
├── inspect_telugu_tokens.py        # Telugu token inspection utilities
├── select_expansion_candidates.py  # Candidate selection for expansion
├── verify_spelling_candidates.py   # Spelling candidate verification
├── fix_romanized_extraction.py     # Fix romanized Telugu extraction
├── export_conflicts.py             # Export conflicting annotations
├── validate_batch2.py              # Batch 2 validation
├── .gitignore                      # Git ignore rules
├── requirements.txt                # Python dependencies
└── README.md                       # This file

datasets/
  splits/
    train.csv
    validation.csv
    test.csv
  clean_dataset.csv
  codemix_sentiment_data.txt

experiments/
  reports/     # Experiment reports (CSV, JSON, Markdown)
  predictions/ # Model predictions
  metrics/     # Evaluation metrics
  logs/        # Experiment logs
```

## Setup

```bash
# Clone the repository
git clone https://github.com/pavankalyan444-Max/telugu-english-paper.git
cd telugu-english-paper

# Install dependencies
pip install -r requirements.txt
```

## Running Scripts

```bash
# Analyze the dataset
python analyze_dataset.py

# Train the baseline model
python train_baseline.py

# Extract Telugu tokens
python extract_telugu_tokens.py

# Find spelling candidates
python find_spelling_candidates.py

# Validate manual verification CSV
python validate_manual_verification.py
```

## Data Format

The dataset contains Telugu-English code-mixed sentences with sentiment labels (POS, NEG, NTL) and word-level language tags (TE for Telugu, EN for English).

## License

MIT License
