from fastapi import FastAPI, HTTPException, Request
from .schemas import Transaction
from pydantic import BaseModel
from src.risk_scorer import RiskScorer
from src.backlog_manager import BacklogManager
from src.bla_engine import BLAEngine
import joblib, time

app = FastAPI()

# Load once at startup
bla = BLAEngine()
# In production, load pre-built profiles from DB/disk
risk_scorer = RiskScorer(bla, {
    'rf': 'models/rf_model.pkl', 'xgb': 'models/xgb_model.pkl',
    'knn': 'models/knn_model.pkl', 'svm': 'models/svm_model.pkl'
})
backlog = BacklogManager()

@app.post("/analyze-transaction")
async def analyze(transaction: Transaction):
    txn_dict = transaction.dict()
    risk_score, bla_details, ml_prob = risk_scorer.overall_risk(txn_dict)
    held = backlog.evaluate_and_hold(txn_dict, risk_score, bla_details)
    return {
        "risk_score": risk_score,
        "held": held,
        "anomaly_details": bla_details
    }

@app.post("/user-response/{txn_id}")
async def user_response(txn_id: str, response: str):
    result = backlog.user_confirmation(txn_id, response)
    return {"result": result}

@app.get("/queue")
async def get_queue():
    return backlog.get_pending_queue()