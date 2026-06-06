# risk_scorer.py (fixed)
import joblib
import numpy as np

class RiskScorer:
    def __init__(self, bla_engine, ml_models_paths, weights=None):
        self.bla = bla_engine
        self.models = {}
        for name, path in ml_models_paths.items():
            self.models[name] = joblib.load(path)
        # Weights for combining ML probabilities
        self.ml_weights = weights if weights else {'rf': 0.4, 'xgb': 0.4, 'knn': 0.1, 'svm': 0.1}
        
    def compute_ml_risk(self, features):
        """
        features: dict or DataFrame row with V1-V28 and Amount.
        Returns fraud probability (0-1) as a plain float.
        """
        import pandas as pd
        if isinstance(features, dict):
            df = pd.DataFrame([features])
        else:
            df = features
        
        probas = {}
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(df)[0, 1]
                proba = float(proba)   # ← Convert to plain Python float
            else:
                # fallback: use decision function scaled
                dec = model.decision_function(df)
                proba = 1 / (1 + np.exp(-dec))
                proba = float(proba)   # ← Convert to plain Python float
            probas[name] = proba
        
        combined = sum(self.ml_weights[m] * probas[m] for m in probas)
        return float(combined)         # ← Final conversion for safety
    
    def overall_risk(self, transaction):
        """
        transaction: enriched row including BLA fields.
        Returns risk score 0-100 as float, bla_result dict, ml_risk as float.
        """
        bla_result = self.bla.score_transaction(transaction)
        bla_score = bla_result['anomaly_score']
        
        # ML input: V1-V28 + Amount
        ml_input = {f'V{i}': transaction[f'V{i}'] for i in range(1, 29)}
        ml_input['Amount'] = transaction['Amount']
        ml_risk = self.compute_ml_risk(ml_input)
        
        # Blend: 60% ML, 40% BLA
        risk = 0.6 * ml_risk + 0.4 * bla_score
        return float(risk * 100), bla_result, float(ml_risk)
        