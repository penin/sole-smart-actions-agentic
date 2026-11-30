"""The three language workbooks and Ricardo's v6 evaluation splits, reproduced exactly.

Notebook v6 (``research/multilingual_v6``, Sections 2 and 4):

* reads the ``Training Data`` sheet of the English (V5), Fijian (V1) and Mixed (V1) workbooks;
* collapses whitespace, keeps the 8 core intents + ``UNKNOWN_INTENT`` (``CHECK_SPENDING`` is set aside);
* removes duplicates across languages (training copy first; 0 removed in the v6 run);
* uses each workbook's own ``split`` column; ``UNKNOWN_INTENT`` rows (evaluation only) are split 50/50 per language
  with ``RandomState(1234)``: one half tuned the thresholds, the other half is held out (the test pool).

The deployed Goldfish model was refit on train + validation, so only ``test`` and ``unknown_holdout`` are clean
for evaluating it. Nothing here modifies the workbooks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import resolve

LANGUAGE_FILES = {
    "English": "data/raw/Sole_Smart_Actions_Intent_Training_v5_Deduplicated.xlsx",
    "Fijian": "data/raw/Sole_Smart_Actions_Fijian_V1.xlsx",
    "Mixed": "data/raw/Sole_Smart_Actions_Mixed_V1.xlsx",
}
LANGUAGES = list(LANGUAGE_FILES)
V6_CLASSES = ["TRANSFER_MONEY", "CHECK_BALANCE", "VIEW_TRANSACTIONS", "WITHDRAW_MONEY",
              "BILL_PAY", "HELP_SUPPORT", "MANAGE_CONTACTS", "VIEW_GROUP"]
UNKNOWN = "UNKNOWN_INTENT"
V6_SEED = 1234
SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2, "evaluation_only": 3}


def load_all_languages() -> pd.DataFrame:
    """Every row of the three workbooks (including CHECK_SPENDING), with a ``language`` column."""
    frames = [pd.read_excel(resolve(path), sheet_name="Training Data").assign(language=language)
              for language, path in LANGUAGE_FILES.items()]
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df


def v6_splits() -> pd.DataFrame:
    """Ricardo's working sample with a ``subset`` column: train / validation / test / unknown_tune / unknown_holdout."""
    dat = load_all_languages()
    dat = dat.loc[dat["intent"].isin(V6_CLASSES + [UNKNOWN])].reset_index(drop=True)
    dat = (dat.assign(key=lambda d: d["text"].str.lower().str.strip(),
                      priority=lambda d: d["split"].map(SPLIT_PRIORITY))
              .sort_values("priority", kind="stable").drop_duplicates(subset="key").sort_index()
              .drop(columns=["key", "priority"]).reset_index(drop=True))
    subset = dat["split"].where(dat["intent"] != UNKNOWN, None).astype(object)
    unknown = np.where(dat["intent"].values == UNKNOWN)[0]
    rng = np.random.RandomState(V6_SEED)
    for language in LANGUAGES:
        shuffled = rng.permutation(unknown[dat["language"].values[unknown] == language])
        subset.iloc[shuffled[: len(shuffled) // 2]] = "unknown_tune"
        subset.iloc[shuffled[len(shuffled) // 2:]] = "unknown_holdout"
    dat["subset"] = subset.values
    return dat
