"""Reproducible synthetic customers, contacts, billers, bills and transaction history (FJD).

All names, numbers and accounts are invented for the prototype. ``build_seed()`` always returns the same data, so
``MockSoleBank.reset()`` restores a known state for demos, tests and evaluation runs.
"""

from __future__ import annotations

from copy import deepcopy

BILLERS = {  # Sole's biller directory (synthetic account formats)
    "EFL": {"name": "Energy Fiji Limited (EFL)", "category": "electricity"},
    "WAF": {"name": "Water Authority of Fiji (WAF)", "category": "water"},
    "VODAFONE": {"name": "Vodafone Fiji", "category": "mobile"},
    "DIGICEL": {"name": "Digicel Fiji", "category": "mobile"},
}


def _tx(tx_id, date, kind, amount, description, *, contact_id=None, biller=None, category=None, fee="0.00",
        direction="debit"):
    return {"id": tx_id, "date": date, "type": kind, "amount": amount, "fee": fee, "direction": direction,
            "description": description, "contact_id": contact_id, "biller": biller, "category": category}


_SEED = {
    "CUST-001": {
        "profile": {"name": "Litia Naivalu", "tier": "standard", "status": "active"},
        "simulated_pin": "2468",
        "wallet_balance": "1280.75",
        "holds": "30.00",                       # pending card hold: available = wallet - holds = 1,250.75
        "contacts": [
            {"id": "CON-101", "name": "Jone Waqainabete", "mobile": "+679 701 0101"},
            {"id": "CON-102", "name": "Jone Ratu", "mobile": "+679 701 0102"},
            {"id": "CON-103", "name": "Mere Tawake", "mobile": "+679 701 0103"},
            {"id": "CON-104", "name": "Sera Vakalala", "mobile": "+679 701 0104"},
            {"id": "CON-105", "name": "Peni Rabuka", "mobile": "+679 701 0105"},
        ],
        "registered_billers": [
            {"biller": "EFL", "account_ref": "EFL-4410-2291"},
            {"biller": "WAF", "account_ref": "WAF-88-1902"},
            {"biller": "VODAFONE", "account_ref": "VF-679-7010001"},
        ],
        "bills": [
            {"id": "BILL-EFL-2611", "biller": "EFL", "amount": "86.40", "due_date": "2026-11-28", "status": "outstanding"},
            {"id": "BILL-WAF-2611", "biller": "WAF", "amount": "42.15", "due_date": "2026-12-05", "status": "outstanding"},
        ],
        "transactions": [
            _tx("TX-1001", "2026-09-05", "bill_payment", "92.10", "Energy Fiji Limited (EFL)", biller="EFL", category="electricity"),
            _tx("TX-1002", "2026-09-19", "transfer", "60.00", "Transfer to Jone Ratu", contact_id="CON-102", fee="0.25"),
            _tx("TX-1003", "2026-10-02", "merchant_payment", "38.90", "MH Supermarket Suva", category="groceries"),
            _tx("TX-1004", "2026-10-11", "transfer", "100.00", "Transfer to Mere Tawake", contact_id="CON-103", fee="0.25"),
            _tx("TX-1005", "2026-10-27", "bill_payment", "79.20", "Energy Fiji Limited (EFL)", biller="EFL", category="electricity"),
            _tx("TX-1006", "2026-10-30", "deposit", "850.00", "Salary deposit", direction="credit", category="income"),
            _tx("TX-1007", "2026-11-03", "transfer", "40.00", "Transfer to Jone Ratu", contact_id="CON-102", fee="0.25"),
            _tx("TX-1008", "2026-11-06", "bill_payment", "45.80", "Water Authority of Fiji (WAF)", biller="WAF", category="water"),
            _tx("TX-1009", "2026-11-09", "withdrawal", "100.00", "Cash out, agent Nausori", category="cash"),
            _tx("TX-1010", "2026-11-14", "transfer", "25.00", "Transfer to Jone Ratu", contact_id="CON-102", fee="0.25"),
            _tx("TX-1011", "2026-11-14", "transfer", "15.00", "Transfer to Jone Waqainabete", contact_id="CON-101", fee="0.25"),
            _tx("TX-1012", "2026-11-17", "bill_payment", "20.00", "Energy Fiji Limited (EFL) prepaid", biller="EFL", category="electricity"),
            _tx("TX-1013", "2026-11-17", "merchant_payment", "54.35", "MH Supermarket Suva", category="groceries"),
            _tx("TX-1014", "2026-11-17", "transfer", "30.00", "Transfer to Mere Tawake", contact_id="CON-103", fee="0.25"),
            _tx("TX-1015", "2026-11-19", "merchant_payment", "12.50", "Bus fare top-up", category="transport"),
        ],
    },
    "CUST-002": {
        "profile": {"name": "Viliame Koroi", "tier": "standard", "status": "active"},
        "simulated_pin": "1357",
        "wallet_balance": "312.40",
        "holds": "0.00",
        "contacts": [
            {"id": "CON-201", "name": "Jone Ratu", "mobile": "+679 702 0201"},
            {"id": "CON-202", "name": "Ana Lesuma", "mobile": "+679 702 0202"},
        ],
        "registered_billers": [{"biller": "DIGICEL", "account_ref": "DG-679-9020002"}],
        "bills": [{"id": "BILL-DG-2611", "biller": "DIGICEL", "amount": "35.00", "due_date": "2026-11-30", "status": "outstanding"}],
        "transactions": [
            _tx("TX-2001", "2026-11-02", "transfer", "20.00", "Transfer to Ana Lesuma", contact_id="CON-202", fee="0.25"),
            _tx("TX-2002", "2026-11-12", "bill_payment", "35.00", "Digicel Fiji", biller="DIGICEL", category="mobile"),
        ],
    },
}


def build_seed() -> dict:
    return deepcopy(_SEED)
