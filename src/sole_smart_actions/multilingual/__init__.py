"""Assignment 2: multilingual intent classification (English / Fijian / mixed) behind one prediction interface.

* ``language``   rule-based language detection for model routing (English vs Fijian present)
* ``goldfish``   Ricardo's fine-tuned Goldfish Fijian classifier with temperature + three-tier gate
* ``english``    the Assignment 1 English classifiers (TF-IDF by default) with their own threshold
* ``router``     language routing + the unified prediction interface consumed by the demo (and later the agent)
* ``data``       the three language workbooks and Ricardo's v6 evaluation splits
"""

from ..config import CONFIG_DIR, _read

GOLDFISH_ID = "goldfish_fijian"


def load_multilingual_config() -> dict:
    return _read(CONFIG_DIR / "multilingual.yaml")
