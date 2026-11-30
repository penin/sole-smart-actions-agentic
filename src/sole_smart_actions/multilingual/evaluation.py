"""Outcome measures from notebook v6, reproduced exactly so Ricardo's reported numbers can be checked.

``y`` holds class indices for supported commands and -1 for unsupported (UNKNOWN_INTENT) commands.
"""

from __future__ import annotations

import numpy as np

from .goldfish import ABSTAIN, predict_labels


def gate_outcomes(proba: np.ndarray, y: np.ndarray, threshold: float, money_ids: list[int]) -> dict:
    """Notebook v6, Section 12.2: two-way gate (open above ``threshold``, otherwise fallback)."""
    confidence, pred = proba.max(axis=1), predict_labels(proba)
    accept = (confidence >= threshold) & (pred != ABSTAIN)
    supported, unsupported = y >= 0, y < 0
    money = np.isin(pred, money_ids)
    wrong = supported & accept & (pred != y)
    s, u = max(supported.sum(), 1), max(unsupported.sum(), 1)
    return {"Routed correctly": (supported & accept & (pred == y)).sum() / s,
            "Fallback": (supported & ~accept).sum() / s,
            "Wrong workflow": wrong.sum() / s,
            "Wrong money workflow": (wrong & money).sum() / s,
            "Unsupported rejected": (unsupported & ~accept).sum() / u,
            "Unsupported accepted": (unsupported & accept).sum() / u,
            "Unsupported into money workflow": (unsupported & accept & money).sum() / u}


def tiered_outcomes(proba: np.ndarray, y: np.ndarray, open_threshold: float, menu_threshold: float,
                    menu_size: int, money_ids: list[int]) -> dict:
    """Notebook v6, Section 13.9: three-tier gate (open / menu / not understood)."""
    confidence, pred = proba.max(axis=1), predict_labels(proba)
    decided = pred != ABSTAIN
    open_ = decided & (confidence >= open_threshold)
    menu = decided & ~open_ & (confidence >= menu_threshold)
    in_menu = (np.argsort(-proba, axis=1)[:, :menu_size] == y[:, None]).any(axis=1)
    supported, unsupported = y >= 0, y < 0
    money = np.isin(pred, money_ids)
    wrong = supported & open_ & (pred != y)
    s, u = max(supported.sum(), 1), max(unsupported.sum(), 1)
    return {"Open, correct": (supported & open_ & (pred == y)).sum() / s,
            "Menu, intent offered": (supported & menu & in_menu).sum() / s,
            "Menu, intent missing": (supported & menu & ~in_menu).sum() / s,
            "Not understood": (supported & ~open_ & ~menu).sum() / s,
            "Wrong workflow": wrong.sum() / s,
            "Wrong money workflow": (wrong & money).sum() / s,
            "Unsupported: not understood": (unsupported & ~open_ & ~menu).sum() / u,
            "Unsupported: menu": (unsupported & menu).sum() / u,
            "Unsupported accepted": (unsupported & open_).sum() / u,
            "Unsupported into money workflow": (unsupported & open_ & money).sum() / u}


def parse_share(value) -> float:
    """'81.1%' -> 0.811; numbers pass through."""
    if isinstance(value, str) and value.strip().endswith("%"):
        return float(value.strip().rstrip("%")) / 100
    return float(value)
