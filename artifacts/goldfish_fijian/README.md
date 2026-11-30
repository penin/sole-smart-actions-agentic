# Fine-tuned Goldfish Fijian (deployed model from notebook v6)

Ricardo's deployed multilingual intent classifier, the default for **Fijian and mixed Fijian-English** commands in
Assignment 2. It was copied unchanged (byte for byte) from his v6 project folder (`Fijian_English/model/`). Details
of how it was trained are in `research/multilingual_v6/` and `model_card.json`.

| File | In Git | Purpose |
|---|---|---|
| `config.json` | yes | GPT-2 sequence-classification config, 8 intent labels, stored dtype float16 |
| `tokenizer.json`, `tokenizer_config.json` | yes | Goldfish tokenizer; adds `[CLS]` … `[SEP]` itself; needs transformers 5.x |
| `routing.json` | yes | temperature 1.4605, open threshold 0.988, menu threshold 0.36, menu size 3, max 40 tokens |
| `model.safetensors` (250 MB) | **no** | the fine-tuned weights; see below |
| `model_card.json` | yes | provenance, settings and the SHA-256 of every file |

## Placing the weights

`model.safetensors` is **not stored in Git** (`.gitignore`) until we agree how to distribute it. Copy it into this
folder, then check it:

```powershell
# from the repository root
Copy-Item "<Ricardo's v6 folder>\model\model.safetensors" artifacts\goldfish_fijian\
(Get-FileHash artifacts\goldfish_fijian\model.safetensors -Algorithm SHA256).Hash
# expected: DDFB921E206749B673D25E1CC53E3FD2E08BE7DC06A79A499D0D3072485E37A2
```

Without the file, everything else still works. The English models, the Assignment 1 demo and the language detector
run as usual; Goldfish requests return an explanation instead of a prediction, and its tests are skipped.

## Loading

```python
from sole_smart_actions.multilingual.goldfish import GoldfishFijianClassifier
gf = GoldfishFijianClassifier("artifacts/goldfish_fijian")   # device="auto" (cuda if available), dtype="float32"
proba = gf.predict_proba(["Au via vakauta na ilavo vei Jone"])  # calibrated, columns = gf.class_order
gate = gf.gate(proba[0])                                      # three-tier gate from routing.json
```

Underneath, this uses `AutoModelForSequenceClassification.from_pretrained` and `AutoTokenizer.from_pretrained` on
this folder. The files are never modified: the half-precision weights are upcast to float32 in memory, which works
on CPU and matches the notebook's evaluation numerically. `dtype="float16"` is available on CUDA only.

## Licence and redistribution

- **Base model:** `goldfish-models/fij_latn_full`, Apache-2.0 (Hugging Face model page). The fine-tuned weights are a
  derivative work, so redistribution must keep the Apache-2.0 licence and notice and credit the Goldfish authors
  (Chang et al., 2024, arXiv:2408.10441).
- **Fine-tuning:** Ricardo's work, as a team member. Agree with him before publishing the weights outside the private
  team repository.
