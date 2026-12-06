"""Shared fixtures. The real workbook is used read-only; models are small and fit in well under a second."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

# Customer support tests never touch the private knowledge base or the real runtime logs: every run gets a temporary
# copy of the PUBLIC demo knowledge base and a temporary runtime folder (set before anything reads the settings).
_SUPPORT_TMP = Path(tempfile.mkdtemp(prefix="sole_support_tests_"))
shutil.copy(Path(__file__).resolve().parents[1] / "knowledge_base" / "demo" / "sole_faq_public_demo.json",
            _SUPPORT_TMP / "kb.json")
os.environ["SUPPORT_KB_PATH"] = str(_SUPPORT_TMP / "kb.json")
os.environ["SUPPORT_RUNTIME_DIR"] = str(_SUPPORT_TMP / "runtime")
os.environ["SUPPORT_ACADEMIC_DEMO_MODE"] = "true"
os.environ["APP_ENV"] = "development"
# TF-IDF by default (fast, no model); semantic / hybrid tests switch the mode explicitly.
os.environ["SUPPORT_RETRIEVAL_MODE"] = "tfidf"

import numpy as np  # noqa: E402
import pytest

from sole_intent.data_loader import get_splits, load_dataset
from sole_intent.train import build_pipeline, fit_pipeline
from sole_intent.utils import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def labels(cfg):
    return cfg["labels"]


@pytest.fixture(scope="session")
def df(cfg):
    return load_dataset(cfg)


@pytest.fixture(scope="session")
def splits(df, cfg):
    return get_splits(df, cfg)


@pytest.fixture(scope="session")
def default_params(cfg):
    p = cfg["model"]["default_params"]
    return {"ngram_range": tuple(p["ngram_range"]), "C": p["C"], "binary": p["binary"]}


@pytest.fixture(scope="session")
def fitted_pipeline(splits, cfg, labels, default_params):
    pipe, _ = fit_pipeline(build_pipeline(default_params, cfg), splits.train["text"], splits.train["intent"], labels)
    return pipe


@pytest.fixture
def toy_proba():
    """Three classes, four rows, columns in canonical order [A, B, C]."""
    return np.array([[0.7, 0.2, 0.1],
                     [0.4, 0.35, 0.25],
                     [0.1, 0.1, 0.8],
                     [0.34, 0.33, 0.33]])
