# bla_engine.py
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from collections import defaultdict

class BLAEngine:
    """
    Builds baseline profiles per cardholder and scores anomalies.
    Profiles include: typical amount (mean/std), location radius,
    spending categories set, transaction frequency per hour.
    """
    def __init__(self, geo_threshold_km=50, amount_std_multiplier=3):
        self.profiles = {}               # cardholder_id -> profile dict
        self.geo_threshold_km = geo_threshold_km
        self.amount_std_multiplier = amount_std_multiplier
        
    def build_profiles(self, historical_df):
        """
        historical_df must have columns:
        cardholder_id, Amount, merchant_lat, merchant_lon, category, transaction_time
        """
        grouped = historical_df.groupby('cardholder_id')
        for ch, group in grouped:
            # Amount stats
            amt_mean = group['Amount'].mean()
            amt_std = group['Amount'].std(ddof=0) if len(group) > 1 else 0
            
            # Location centroid (median to be robust)
            lat_median = group['merchant_lat'].median()
            lon_median = group['merchant_lon'].median()
            
            # Typical categories
            typical_categories = set(group['category'].unique())
            
            # Frequency: transactions per hour over the period
            group = group.sort_values('transaction_time')
            time_diffs = group['transaction_time'].diff().dropna().dt.total_seconds()/3600
            # Prevent division by zero if only one transaction
            if len(time_diffs) > 0:
                avg_txn_per_hour = 1.0 / time_diffs.mean() if time_diffs.mean() > 0 else 0
            else:
                avg_txn_per_hour = 0
            
            self.profiles[ch] = {
                'amount_mean': amt_mean,
                'amount_std': amt_std,
                'location_center': (lat_median, lon_median),
                'typical_categories': typical_categories,
                'avg_txn_per_hour': avg_txn_per_hour,
                'total_txns': len(group)
            }
    
    def score_transaction(self, transaction):
        """
        Returns dict with:
        - anomaly_score (0-1)
        - geo_mismatch (bool)
        - amount_deviation (z-score)
        - category_novel (bool)
        - frequency_flag (bool)
        """
        ch = transaction['cardholder_id']
        if ch not in self.profiles:
    # Unknown cardholder — assign a moderate anomaly instead of 1.0
             return {'anomaly_score': 0.5, 'geo_mismatch': True, 
                     'amount_deviation': 0, 'category_novel': False, 'frequency_flag': False}
        
        profile = self.profiles[ch]
        scores = []
        
        # 1. Location mismatch
        txn_loc = (transaction['merchant_lat'], transaction['merchant_lon'])
        home_loc = profile['location_center']
        distance_km = geodesic(txn_loc, home_loc).km
        geo_mismatch = distance_km > self.geo_threshold_km
        location_score = min(distance_km / 500, 1.0)  # scale linearly up to 500km
        scores.append(location_score)
        
        # 2. Amount deviation (z-score)
        amt = transaction['Amount']
        mean = profile['amount_mean']
        std = profile['amount_std'] if profile['amount_std'] > 0 else 1.0
        z_score = abs(amt - mean) / std
        amount_deviation = z_score
        amount_flag = z_score > self.amount_std_multiplier
        amount_score = min(z_score / 5, 1.0)  # cap at z=5
        scores.append(amount_score)
        
        # 3. Category novelty
        category = transaction['category']
        category_novel = category not in profile['typical_categories']
        category_score = 1.0 if category_novel else 0.0
        scores.append(category_score)
        
        # 4. Frequency spike (simple check: if transaction_time is too close to last)
        # In real system we'd maintain a timestamp of last transaction per cardholder.
        # Here we just flag if there is any frequency concern (e.g., >5 txns per hour)
        freq_flag = profile['avg_txn_per_hour'] > 5  # heuristic threshold
        freq_score = 0.5 if freq_flag else 0.0
        scores.append(freq_score)
        
        # Combine scores (weighted average)
        weights = [0.4, 0.3, 0.2, 0.1]  # location, amount, category, frequency
        anomaly_score = sum(w*s for w, s in zip(weights, scores))
        
        return {
            'anomaly_score': min(anomaly_score, 1.0),
            'geo_mismatch': geo_mismatch,
            'amount_deviation': amount_deviation,
            'category_novel': category_novel,
            'frequency_flag': freq_flag
        }