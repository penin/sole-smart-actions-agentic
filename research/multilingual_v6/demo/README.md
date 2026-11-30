# Demo: routing function

The model and its settings are in `../model/`; `routing.json` holds the thresholds and the temperature. The values come from the notebook run (Sections 12 and 13.9).

Flow: command (English, Fijian or mixed) → fine-tuned Goldfish Fijian → probabilities calibrated with the temperature (1.46) → three-tier gate:
- confidence **≥ 0.988**: open the predicted workflow
- **0.36 to 0.988**: show a menu with the 3 most likely intents + "something else"
- **< 0.36**: "we did not understand", ask to rephrase / offer help

## Code (Section 14 of the notebook)
```python
NOT_UNDERSTOOD = "not understood: ask to rephrase / help"


def route(command, name=None):
    """Intent, calibrated confidence and the action the app would take for one command."""
    name = name or DEPLOYED_NAME
    if name == DEPLOYED_NAME:
        open_threshold, menu_threshold = OPEN_THRESHOLD, MENU_THRESHOLD
    else:   # other models keep their two-way gate from Section 12
        open_threshold = menu_threshold = float(gate_results.set_index("Model").loc[name, "Threshold"])
    proba = apply_temperature(PREDICTORS[name](command)[None, :], TEMPERATURE[name])
    pred, confidence = int(predict_labels(proba)[0]), float(proba.max())
    if pred == ABSTAIN:
        return "—", confidence, NOT_UNDERSTOOD
    intent = CLASSES[pred]
    if confidence >= open_threshold:
        action = f"open {intent}"
    elif confidence >= menu_threshold:
        options = [CLASSES[k] for k in np.argsort(-proba[0])[:MENU_SIZE]]
        action = "menu: " + " / ".join(options) + " / something else"
    else:
        action = NOT_UNDERSTOOD
    return intent, confidence, action


print(f"Routing with {DEPLOYED_NAME} (open >= {OPEN_THRESHOLD:.3f}, menu >= {MENU_THRESHOLD:.2f})\n")
examples = ["Send 20 to my mum", "transfer didn't go through", "how much do I have",
            "show what I withdrew last week", "pay fiji water", "book me a taxi"]
# plus two held-out test commands and one unsupported command in Fijian and in mixed language
for language_name in ["Fijian", "Mixed"]:
    examples += list(texts[test_idx[language[test_idx] == language_name]][[0, 100]])
    examples += list(texts[unk_hold_idx[language[unk_hold_idx] == language_name]][:1])
for command in examples:
    intent, confidence, action = route(command)
    print(f"{command[:60]:60s} -> {intent:18s} {confidence:6.1%}   {action}")
```

## Output of the run
```
Routing with Fine-tuned Goldfish Fijian (open >= 0.988, menu >= 0.36)

Send 20 to my mum                                            -> TRANSFER_MONEY      99.8%   open TRANSFER_MONEY
transfer didn't go through                                   -> VIEW_TRANSACTIONS   68.5%   menu: VIEW_TRANSACTIONS / HELP_SUPPORT / TRANSFER_MONEY / something else
how much do I have                                           -> CHECK_BALANCE       99.8%   open CHECK_BALANCE
show what I withdrew last week                               -> VIEW_TRANSACTIONS   49.7%   menu: VIEW_TRANSACTIONS / CHECK_BALANCE / WITHDRAW_MONEY / something else
pay fiji water                                               -> BILL_PAY            96.3%   menu: BILL_PAY / VIEW_GROUP / HELP_SUPPORT / something else
book me a taxi                                               -> BILL_PAY            65.1%   menu: BILL_PAY / CHECK_BALANCE / TRANSFER_MONEY / something else
E rawa niu raica na lisi ni noqu sausaumi ena siga Vakarauwa -> VIEW_TRANSACTIONS   99.9%   open VIEW_TRANSACTIONS
Me saumi na bili ni livaliva e va na dola                    -> BILL_PAY            99.9%   open BILL_PAY
Vakaraitaka na itukutuku ni veiyasai vuravura ena vula o Jan -> VIEW_TRANSACTIONS   59.0%   menu: VIEW_TRANSACTIONS / VIEW_GROUP / CHECK_BALANCE / something else
Vukei au meu raica na payment history ena vula o December    -> VIEW_TRANSACTIONS   98.0%   menu: VIEW_TRANSACTIONS / BILL_PAY / HELP_SUPPORT / something else
E rawa niu settle taka na internet bill e dua na drau na dol -> BILL_PAY            99.9%   open BILL_PAY
Au via download taka na movie ena vula qo                    -> VIEW_TRANSACTIONS   48.5%   menu: VIEW_TRANSACTIONS / CHECK_BALANCE / MANAGE_CONTACTS / something else
```

**Model included** in `../model/`: fine-tuned Goldfish Fijian (GPT-2 architecture, 125M parameters) in half precision (250 MB), with its tokenizer and `routing.json`.
Load it with `AutoModelForSequenceClassification.from_pretrained("model")` and `AutoTokenizer.from_pretrained("model")`.
Use transformers 5.x: the saved tokenizer config needs it. The tokenizer adds `[CLS]` at the start by itself, as in training.
It was checked on a Mac: it gives the same intents and confidences as the output above, up to rounding (half precision).
