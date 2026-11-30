"""Generate the multilingual gate fixture shared by the Python and TypeScript tests.

The Python gates (Goldfish three-tier, ``goldfish.three_tier_gate``; English single threshold,
``english.single_threshold_gate``) produce the expected results; the frontend's ``src/lib/gate.ts`` must reproduce
them exactly (``src/__tests__/gate.test.ts``). Probabilities are real model outputs on the multilingual sample
commands (calibrated for Goldfish, raw for TF-IDF), plus exact-boundary and abstention cases.

    .venv\\Scripts\\python demo\\backend\\generate_gate_cases.py      (needs the Goldfish weights)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths  # noqa: E402,F401
from sole_smart_actions.multilingual.english import EnglishIntentClassifier, single_threshold_gate  # noqa: E402
from sole_smart_actions.multilingual.router import MultilingualRouter  # noqa: E402
from sole_smart_actions.multilingual.goldfish import three_tier_gate  # noqa: E402

FIXTURE = paths.DEMO_DIR / "frontend" / "src" / "__tests__" / "fixtures" / "gate_cases.json"
KEYS = ("action", "intent", "menu_options")


def build_cases() -> dict:
    router = MultilingualRouter()
    gf, tfidf = router.goldfish, EnglishIntentClassifier("tfidf")
    samples = json.loads((paths.FRONTEND_DATA / "multilingualSamples.json").read_text(encoding="utf-8"))
    texts = [c["text"] for cat in samples["categories"] for c in cat["commands"]]
    gf_proba, tf_proba = gf.predict_proba(texts), tfidf.predict_proba(texts)
    cases = []

    def three(name, p, o, m):
        g = three_tier_gate(p, gf.class_order, o, m, gf.menu_size)
        cases.append({"kind": "three_tier", "name": name, "class_order": gf.class_order,
                      "probabilities": [float(x) for x in p], "open_threshold": o, "menu_threshold": m,
                      "menu_size": gf.menu_size, "expected": {k: g[k] for k in KEYS}})

    def single(name, p, t):
        g = single_threshold_gate(p, tfidf.class_order, t)
        cases.append({"kind": "single_threshold", "name": name, "class_order": tfidf.class_order,
                      "probabilities": [float(x) for x in p], "threshold": t,
                      "expected": {k: g[k] for k in KEYS}})

    for text, p, q in zip(texts, gf_proba, tf_proba):
        for o, m in [(gf.open_threshold, gf.menu_threshold), (0.9, 0.5), (0.5, 0.5), (1.0, 0.0), (0.0, 0.0)]:
            three(f"{text!r} goldfish @ {o}/{m}", p, o, m)
        c = float(p.max())
        three(f"{text!r} goldfish open == confidence", p, c, min(gf.menu_threshold, c))
        three(f"{text!r} goldfish open = confidence + 1ulp", p, float(np.nextafter(c, 1.0)), min(gf.menu_threshold, c))
        three(f"{text!r} goldfish menu == confidence", p, 1.0, c)
        for t in (0.0, tfidf.default_threshold, 0.5, 0.9, 1.0):
            single(f"{text!r} tfidf @ {t}", q, t)
        cq = float(q.max())
        single(f"{text!r} tfidf @ confidence (equal)", q, cq)
        single(f"{text!r} tfidf @ confidence + 1ulp", q, float(np.nextafter(cq, 1.0)))
    uniform = np.full(len(gf.class_order), 1 / len(gf.class_order))
    three("uniform -> abstain (notebook ABSTAIN)", uniform, gf.open_threshold, gf.menu_threshold)
    three("uniform -> abstain even with zero thresholds", uniform, 0.0, 0.0)
    return {"generated_by": "demo/backend/generate_gate_cases.py", "cases": cases}


def main() -> None:
    data = build_cases()
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"Wrote {len(data['cases'])} gate cases to {FIXTURE}")


if __name__ == "__main__":
    main()
