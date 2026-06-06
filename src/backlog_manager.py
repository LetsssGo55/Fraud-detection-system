# backlog_manager.py
import uuid
import time
import threading
from .alert_system import send_verification_alert   # relative import

class BacklogManager:
    """
    Holds suspicious transactions, triggers verification, resolves.
    """
    def __init__(self, risk_threshold=40, timeout_seconds=300):
        self.queue = {}              # txn_id -> transaction record
        self.resolved = []           # audit log
        self.risk_threshold = risk_threshold
        self.timeout_seconds = timeout_seconds
        
    def evaluate_and_hold(self, transaction, risk_score, anomaly_details):
        """Returns True if transaction is backlogged, False otherwise."""
        anomaly_score = anomaly_details.get('anomaly_score', 0)
        geo_mismatch = anomaly_details.get('geo_mismatch', False)
        
        # Backlog rules
        should_hold = False
        if risk_score >= self.risk_threshold:
            should_hold = True
        elif anomaly_score > 0.7 and geo_mismatch:
            should_hold = True   # high anomaly + location mismatch
        
        if not should_hold:
            return False
        
        txn_id = str(uuid.uuid4())[:8]
        self.queue[txn_id] = {
            'transaction': transaction,
            'risk_score': risk_score,
            'anomaly_details': anomaly_details,
            'status': 'PENDING',
            'timestamp': time.time()
        }
        
        # Simulate alert to cardholder
        send_verification_alert(transaction['cardholder_id'], txn_id, transaction)
        
        # Start a timer for auto-resolution (in background thread)
        timer = threading.Timer(self.timeout_seconds, self._auto_resolve, args=[txn_id])
        timer.daemon = True
        timer.start()
        
        return True
    
    def _auto_resolve(self, txn_id):
        """Timeout handler: auto-decline if still pending."""
        record = self.queue.get(txn_id)
        if record and record['status'] == 'PENDING':
            record['status'] = 'TIMEOUT_DECLINED'
            self.resolved.append(record)
            del self.queue[txn_id]
            print(f"[AUTO] Transaction {txn_id} auto-declined due to timeout")
    
    def user_confirmation(self, txn_id, user_response):
        """
        user_response: 'CONFIRM' / 'FRAUD'
        """
        record = self.queue.get(txn_id)
        if not record:
            return "Transaction not found or already resolved."
        if user_response.upper() == 'CONFIRM':
            record['status'] = 'APPROVED'
            self.resolved.append(record)
            del self.queue[txn_id]
            print(f"[USER] Transaction {txn_id} approved by cardholder")
            return "Transaction approved."
        elif user_response.upper() == 'FRAUD':
            record['status'] = 'FRAUD_REPORTED'
            self.resolved.append(record)
            del self.queue[txn_id]
            # Freeze card logic would go here
            print(f"[FRAUD] Card {record['transaction']['cardholder_id']} frozen! Incident logged.")
            return "Fraud reported. Card frozen."
    
    def get_pending_queue(self):
        return {k: v['transaction'] for k, v in self.queue.items() if v['status'] == 'PENDING'}