# run_pipeline.py
import pandas as pd
from .bla_engine import BLAEngine
from .backlog_manager import BacklogManager
from .risk_scorer import RiskScorer

def main():
    # 1. Build profiles on historical data (first 80% of transactions)
    df = pd.read_csv('data/processed/creditcard_enriched.csv', parse_dates=['transaction_time'])
    split_idx = int(len(df) * 0.8)
    historical = df.iloc[:split_idx]
    real_time = df.iloc[split_idx:]
    
    bla = BLAEngine()
    bla.build_profiles(historical)
    
    # 2. Load ML models
    risk_scorer = RiskScorer(
        bla_engine=bla,
        ml_models_paths={
            'rf': 'models/rf_model.pkl',
            'xgb': 'models/xgb_model.pkl',
            'knn': 'models/knn_model.pkl',
            'svm': 'models/svm_model.pkl'
        }
    )
    
    # 3. Backlog manager
    backlog = BacklogManager(risk_threshold=40, timeout_seconds=30)
    
    # 4. Simulate real-time stream
    for idx, row in real_time.iterrows():
        risk_score, bla_details, ml_prob = risk_scorer.overall_risk(row)
        held = backlog.evaluate_and_hold(row, risk_score, bla_details)
        
        print(f"Txn {idx}: Amount={row['Amount']:.2f}, Risk={risk_score:.1f}, Held={held}")
        true_label = row['Class']
        if true_label == 1:
            print(f"⚠️ REAL FRAUD → Risk={risk_score:.1f}, Held={held}")
        
        # For demo: randomly simulate user confirmation on held transactions
        if held and risk_score < 70:
            # Simulate user response after short delay (in real life this would come from callback)
            txn_id = list(backlog.queue.keys())[-1]  # last held
            import random
            if random.random() > 0.5:
                backlog.user_confirmation(txn_id, 'CONFIRM')
            else:
                backlog.user_confirmation(txn_id, 'FRAUD')
    
    print("Audit log (resolved transactions):", len(backlog.resolved))

if __name__ == '__main__':
    main()