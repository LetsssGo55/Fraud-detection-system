# alert_system.py
def send_verification_alert(cardholder_id, txn_id, transaction):
    """Mock function that prints an alert instead of sending real SMS/email."""
    msg = (
        f"ALERT to {cardholder_id}: Transaction ID {txn_id} "
        f"of ${transaction['Amount']:.2f} at {transaction.get('merchant_lat','NA')},{transaction.get('merchant_lon','NA')} "
        f"is held. Reply CONFIRM or FRAUD."
    )
    print("[ALERT]", msg)