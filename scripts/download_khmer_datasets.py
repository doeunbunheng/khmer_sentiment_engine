"""Download and prepare public Khmer datasets for model retraining.

Downloads datasets from HuggingFace that cover different business domains:
- Food reviews (Khmer-Profanity)
- News/politics (kh-polarity)
- News with reasoning (khmerpolarity_reasoning)
- Service/transport (bookmebus-reviews)
- Emotions (Text_Emotional_kh)

Usage:
  python scripts/download_khmer_datasets.py
  python scripts/download_khmer_datasets.py --domain food
  python scripts/download_khmer_datasets.py --all
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Dataset configurations
DATASETS = {
    "food": {
        "name": "5oni7a/Khmer-Profanity",
        "description": "Khmer food reviews (25,668 rows)",
        "text_column": "Texts",
        "label_column": "Labels",
        "label_mapping": {},  # Already "positive"/"negative"/"neutral"
    },
    "news_reasoning": {
        "name": "rinabuoy/khmerpolarity_reasoning",
        "description": "Khmer news with reasoning (10,004 rows)",
        "text_column": "input",
        "label_column": "output",
        "label_mapping": {"positive": "positive", "negative": "negative", "neutral": "neutral",
                          "Positive": "positive", "Negative": "negative", "Neutral": "neutral"},
    },
}

def download_dataset(dataset_name):
    """Download a dataset from HuggingFace using datasets library."""
    config = DATASETS[dataset_name]
    print(f"Downloading {config['name']}...")
    
    try:
        # Load dataset (try different splits)
        dataset = load_dataset(config['name'], trust_remote_code=True)
        
        # Get the first split available
        split_name = list(dataset.keys())[0]
        df = dataset[split_name].to_pandas()
        
        print(f"  Downloaded {len(df)} rows (split: {split_name})")
        return df
    except Exception as e:
        print(f"  Error downloading {config['name']}: {e}")
        return None

def prepare_dataset(df, config):
    """Prepare a dataset for training."""
    # Map labels to standard format
    label_col = config["label_column"]
    text_col = config["text_column"]
    
    # Check if columns exist
    if label_col not in df.columns:
        print(f"  Warning: Label column '{label_col}' not found. Available: {list(df.columns)}")
        return None
    if text_col not in df.columns:
        print(f"  Warning: Text column '{text_col}' not found. Available: {list(df.columns)}")
        return None
    
    # Map labels
    if config["label_mapping"]:
        df["label"] = df[label_col].map(config["label_mapping"])
    else:
        df["label"] = df[label_col]
    
    # Keep only needed columns
    df = df[[text_col, "label"]].copy()
    df.columns = ["text", "label"]
    
    # Drop rows with missing labels or text
    df = df.dropna(subset=["label", "text"])
    df = df[df["text"].str.strip().astype(bool)]
    
    # Add source column
    df["source"] = config["name"]
    
    return df

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", help="Specific domain to download (food, news, news_reasoning, service, emotions)")
    parser.add_argument("--all", action="store_true", help="Download all available datasets")
    parser.add_argument("--output", default=PROJECT_ROOT / "data" / "external", help="Output directory")
    args = parser.parse_args()
    
    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    
    datasets_to_download = []
    if args.all:
        datasets_to_download = list(DATASETS.keys())
    elif args.domain:
        if args.domain not in DATASETS:
            print(f"Unknown domain: {args.domain}. Available: {list(DATASETS.keys())}")
            sys.exit(1)
        datasets_to_download = [args.domain]
    else:
        print("Specify --domain <name> or --all")
        sys.exit(1)
    
    all_dfs = []
    for domain in datasets_to_download:
        df = download_dataset(domain)
        if df is not None:
            df = prepare_dataset(df, DATASETS[domain])
            if df is not None:
                all_dfs.append(df)
                
                # Save individual dataset
                output_file = args.output / f"{domain}.csv"
                df.to_csv(output_file, index=False)
                print(f"  Saved to {output_file}")
    
    # Combine all datasets
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined_file = args.output / "combined_khmer.csv"
        combined.to_csv(combined_file, index=False)
        print(f"\nCombined {len(combined)} rows into {combined_file}")
        
        # Print summary
        print("\nSummary:")
        print(f"  Total rows: {len(combined)}")
        print(f"  Label distribution:")
        print(combined["label"].value_counts().to_string())
        print(f"\n  Domain distribution:")
        print(combined["source"].value_counts().to_string())
    else:
        print("\nNo datasets were downloaded successfully.")

if __name__ == "__main__":
    main()
