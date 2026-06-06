# data_generator.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_enriched_dataset(raw_csv='data/raw/creditcard.csv',
                              output_csv='data/processed/creditcard_enriched.csv',
                              n_cardholders=2000, seed=42):
    """Augment Kaggle dataset with cardholder IDs, locations, categories."""
    np.random.seed(seed)
    random.seed(seed)
    
    df = pd.read_csv(raw_csv)
    
    # ---------- Create cardholder profiles ----------
    cardholder_ids = [f'CH{str(i).zfill(6)}' for i in range(n_cardholders)]
    # Each cardholder gets a baseline location and typical categories
    profiles = {}
    for ch in cardholder_ids:
        # Random home coordinates (rough USA range)
        lat = np.random.uniform(25.0, 49.0)
        lon = np.random.uniform(-125.0, -65.0)
        # Preferred spending categories (2-4 categories)
        all_cats = ['grocery', 'electronics', 'travel', 'dining', 'health', 'entertainment', 'fuel', 'clothing']
        preferred = random.sample(all_cats, k=random.randint(2,4))
        profiles[ch] = {
            'home_lat': lat,
            'home_lon': lon,
            'preferred_categories': preferred
        }
    
    # ---------- Assign cardholder to each transaction ----------
    # Use Amount to probabilistically assign – heavy spenders are fewer
    # We'll map each transaction to a random cardholder (for simplicity)
    df['cardholder_id'] = np.random.choice(cardholder_ids, size=len(df))
    
    # ---------- Generate transaction location ----------
    # Normal transactions: near cardholder's home (within 50km)
    # Fraud transactions: far away (1000-5000 km) to simulate location mismatch
    lats, lons = [], []
    for idx, row in df.iterrows():
        ch = row['cardholder_id']
        home_lat = profiles[ch]['home_lat']
        home_lon = profiles[ch]['home_lon']
        if row['Class'] == 1:
            # Fraud: large offset
            lat = home_lat + np.random.uniform(-30, 30)   # distant continent shift
            lon = home_lon + np.random.uniform(-40, 40)
        else:
            # Normal: small jitter (radius ~0.1° ≈ 11km)
            lat = home_lat + np.random.normal(0, 0.05)
            lon = home_lon + np.random.normal(0, 0.05)
        lats.append(lat)
        lons.append(lon)
    df['merchant_lat'] = lats
    df['merchant_lon'] = lons
    
    # ---------- Generate category ----------
    categories = []
    for idx, row in df.iterrows():
        ch = row['cardholder_id']
        if row['Class'] == 1:
            # Often an unusual category not in preferred list
            all_cats = ['grocery', 'electronics', 'travel', 'dining', 'health', 'entertainment', 'fuel', 'clothing']
            choice = random.choice([c for c in all_cats if c not in profiles[ch]['preferred_categories']])
        else:
            choice = random.choice(profiles[ch]['preferred_categories'])
        categories.append(choice)
    df['category'] = categories
    
    # ---------- Generate timestamp ----------
    # Time is seconds from first transaction in original dataset (over 2 days)
    start_date = datetime(2024, 1, 1)
    df['transaction_time'] = df['Time'].apply(lambda t: start_date + timedelta(seconds=int(t)))
    
    # Save
    df.to_csv(output_csv, index=False)
    print(f"Enriched dataset saved to {output_csv}")
    return df

if __name__ == '__main__':
    generate_enriched_dataset()