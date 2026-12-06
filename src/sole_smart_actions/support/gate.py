"""Deterministic support gate: is this message a request for INSTRUCTIONS, an ACTION, or an ACCOUNT-SPECIFIC problem?

    "How do I send $50 to Jone?"        -> instruction   (support answer; financial tools are not available)
    "Send $50 to Jone"                  -> action        (existing transfer workflow)
    "How do I check my balance?"        -> instruction
    "Check my balance" / "What is my balance?" -> action (the customer's real balance via tools)
    "Can I pay for groceries in Fiji from overseas?" -> instruction
    "Can I pay my EFL bill and still have $100 left?" -> action (affordability check on the customer's own account)
    "Where is my RIA transfer from yesterday?" -> account_specific (investigation: escalate, never invent)
    "Someone took money from my account"     -> account_specific (possible fraud: escalate)
    "Can you do it for me?" after a support answer -> do_it (the existing workflow, with confirmation and PIN)
    "E rawa vakacava niu vakacuru i lavo ena noqu akaude?" -> instruction (iTaukei "how can I ...")
    "Au na deposit taka vakacava na ilavo ki na noqu Sole account?" -> instruction (mixed iTaukei-English)
    "Au via vakauta e 50 na dola vei Jone"   -> action (iTaukei "I want to send $50 to Jone")

The gate is code, not a prompt: in an ``instruction`` turn the orchestrator does not offer, and the registry refuses,
every financial tool. The classifier's HELP_SUPPORT intent is used as a hint for messages the gate cannot place.
iTaukei patterns are a DRAFT written by the development team (pending fluent-speaker review).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

INSTRUCTION = re.compile(
    r"^\s*(?:hi|hello|bula|please|kerekere|excuse me|sorry)?[\s,!.]*(?:"
    r"how (?:do|can|could|should|would|does|did) (?:i|we|you|one|someone|a customer|my)\b|how to\b|how long\b|"
    r"what (?:do|should|must) (?:i|we) do to\b|(?:what are the )?steps (?:to|for)\b|"
    r"how much does\b|how many\b|how does\b|how is\b|"
    r"what (?:is|are|does|do|happens|if|should|kind|types?)\b(?!\s+(?:my|the balance|i (?:spent|sent|paid)))|"
    r"what's (?:a|an|the)\b(?!\s+balance)|whats (?:a|an)\b|"
    r"where (?:can|do|is|are|should) (?:i|we|the|a)\b(?!\s+(?:my|money i))|"
    r"why (?:does|do|is|are|can't|cannot|can|should)\b(?!.*\bmy\b)|when (?:can|do|does|is|should|will)\b(?!.*\bmy\b)|"
    r"is (?:it|there) (?:possible|a way|any)\b|are there\b|do you (?:have|support|offer)\b|does sole\b|"
    r"is sole\b|can sole\b|"
    r"(?:can|could|may) (?:i|we|someone|my family|people|a customer)\b(?!.{0,40}\b(?:send|transfer|pay|give|show|check|tell me (?:my|how much))\b.{0,30}(?:\$|\d|fjd|dollars?))|"
    r"(?:can|could|would) you (?:explain|tell me (?:about|how|what|why)|help me (?:understand|with how))\b|"
    r"i (?:forgot|forget|lost|can't remember|cannot remember) my\b|what if i\b|"
    r"explain\b|tell me (?:about|how)\b|help me understand\b|i want to know\b|i'd like to know\b|"
    # iTaukei (draft): "vakacava ..." how, "e rawa (beka) ..." can, "na cava ..." what, "e vei ..." where,
    # "au via kila ..." I want to know
    r"vakacava\b|e vakacava\b|au guilecava\b|.{3,120}\bvakacava\s*\?\s*$|e rawa beka\b|e rawa\b(?!\s+niu sauma.*\$)|na cava\b|e vei\b|au via kila\b|"
    r"o cei\b|ni(?:u)? gauna cava\b|"
    # "vakacava" (how) among the first words: "E caka vakacava meu ...", "Au na deposit taka vakacava ..."
    r"(?:\S+\s+){0,5}vakacava\b|"
    # "E tiko na ...?" (is there / is it available ...?) asked as a question
    r"e tiko\b.{3,150}\?\s*$)", re.I)
# "What is my balance?" / "How much money do I have?" / "how much have I spent": the customer's own data (tools)
ACCOUNT_READ = re.compile(r"\b(my|noqu) (balance|transactions?|spending|statement balance|money left)\b|"
                          r"how much (money )?(do|did|have) i (have|got|sent|send|spent|spend|paid|pay)\b|"
                          r"\bvica na (noqu )?ilavo\b|\bkila (na )?noqu i ?lavo\b|\bafford\b|\bstill have\b|\b(left|leave) over\b|"
                          # the customer's own buckets / savings goals (answered from their data, not from an FAQ)
                          r"\b(my|noqu)\s+(?:[\w']+\s+){0,3}buckets?\b|\bmy savings\b|\bsavings goal\b|"
                          r"\bunlock my\b|\bdo i have enough\b|\bactually spend\b|\bcan i (?:pay|send)\b.{0,40}\bfrom (?:my )?\w+", re.I)
ACTION = re.compile(r"^\s*(?:please\s+|kerekere\s+|can you\s+|could you\s+|would you\s+|i want to\s+|i'd like to\s+|"
                    r"i need to\s+|au via\s+)?(send|transfer|pay|settle|give|show|check|cancel|top up|withdraw|"
                    r"move|put|shift|vakauta|vakau|sauma|solia|vakaraitaka|dikeva)\b", re.I)
HOW_DO_I = re.compile(r"^\s*(?:please\s+|kerekere\s+)?(how (do|can|could|should) (i|we)\b|how to\b|vakacava\b|"
                      r"what (do|should|must) (i|we) do to\b|(what are the )?steps (to|for)\b|"
                      r"(?:\S+\s+){0,5}vakacava\b)", re.I)
AMOUNT = re.compile(r"(?:\$|fjd\s*)\d|\d+(?:\.\d+)?\s*(?:dollars?|dola|fjd)\b", re.I)
# Account-specific investigations (missing / delayed / failed money, fraud, account access beyond instructions)
FRAUD = re.compile(r"\b(fraud|scam|scammed|stolen|stole|hack(ed)?|unauthori[sz]ed|didn'?t (make|authori[sz]e)|"
                   r"someone (took|used|accessed|stole|has)|not me|suspicious|phishing|butako)\b", re.I)
MISSING = re.compile(r"\b(where is|where's|(hasn'?t|has not|haven'?t|have not|didn'?t|did not)\b.{0,40}\b(arrived?|come|"
                     r"received?|gone through|reflected|shown? up)|hasn'?t (arrived|come|gone|been)|has not (arrived|come)|not (arrived|received|"
                     r"showing|reflected)|didn'?t (arrive|go through|come|receive|get)|did not (arrive|go through)|"
                     r"(is|was) (delayed|late|missing|stuck|pending)|taking (too|so) long|still (pending|waiting|not)|"
                     r"(missing|lost|failed|stuck|delayed|disappeared) (payment|deposit|transfer|money|remittance|top ?up)|"
                     r"(payment|deposit|transfer|money|remittance)s? (is |are |was )?(missing|lost|failed|stuck|delayed)|"
                     r"charged twice|double charged|wrong (account|person|amount)|refund)\b", re.I)
OWN = re.compile(r"\b(my|mine|i|i've|i'm|me|noqu|au)\b", re.I)
LOCKED_OUT = re.compile(r"\b(locked out|account (is )?(locked|blocked|frozen|suspended|closed)|can'?t access my account|"
                        r"recover my account|someone changed my)\b", re.I)
DO_IT = re.compile(r"\b(can|could|would|will) you (do|pay|send|make|handle|process|set) (it|that|this|the payment|"
                   r"the transfer|one|them)( for me| now)?\b|\bdo it for me\b|\bdo that for me\b|\b(please )?go ahead\b|"
                   r"\b(yes,? )?(please )?(do it|pay it|send it)( for me| now)?\b|\bcakava (vei au|mada|ga)\b|"
                   r"\bo rawa ni (cakava|sauma|vakauta)\b", re.I)
YES = re.compile(r"^\s*(yes|yeah|yep|sure|ok(ay)?|please|io|ia|vinaka)\b[\s\w,!.]{0,25}$", re.I)
GREETING_ONLY = re.compile(r"^\s*(hi|hello|hey|bula( vinaka)?|good (morning|afternoon|evening)|thanks?( you)?|vinaka( vakalevu)?|"
                           r"ok(ay)?|cool|great)[\s!.?]*$", re.I)


@dataclass
class GateResult:
    kind: str                # instruction | action | account_specific | do_it | none | nonsense
    reason: str
    escalation_reason: str | None = None     # account_specific: fraud | missing_payment | account_access
    source: str = "rules"

    def to_dict(self) -> dict:
        return asdict(self)


def is_nonsense(text: str) -> bool:
    """Clearly unusable input (no letters, a long run of one character, keyboard mash) - answered without an LLM."""
    t = (text or "").strip()
    letters = re.findall(r"[a-zA-Z]", t)
    if len(letters) < 2:
        return True
    if re.search(r"(.)\1{7,}", t):
        return True
    words = re.findall(r"[a-zA-Z]+", t)
    long_consonant = [w for w in words if len(w) >= 7 and not re.search(r"[aeiouy]", w, re.I)]
    return len(words) <= 3 and bool(long_consonant)


def classify(text: str, *, support_context: dict | None = None, classifier_intent: str | None = None,
             classifier_accepted: bool = False, active_task: bool = False) -> GateResult:
    t = (text or "").strip()
    low = t.lower()
    if is_nonsense(t):
        return GateResult("nonsense", "no recognisable words")
    if FRAUD.search(low) and OWN.search(low):
        return GateResult("account_specific", "possible fraud or unauthorised activity on the customer's account",
                          "fraud")
    if MISSING.search(low) and (OWN.search(low) or not re.match(r"^\s*where('s| is)\b", low)):
        # "Why hasn't the money from Mere arrived?" is about a specific payment even without "my"; a bare
        # "where is ..." without "my" is usually a general question ("Where is the nearest Post Fiji?").
        return GateResult("account_specific", "missing, delayed or failed money on the customer's account",
                          "missing_payment")
    if LOCKED_OUT.search(low):
        return GateResult("account_specific", "account access problem beyond the published instructions",
                          "account_access")
    how_question = bool(re.search(r"\b(how|what|why|where|when|vakacava)\b", low))   # "how do I pay it?" asks, not acts
    if support_context and not how_question and (DO_IT.search(low) or (support_context.get("offer") and YES.match(low))):
        return GateResult("do_it", f"asks the assistant to perform the task from the support topic "
                                   f"({support_context.get('topic', 'previous question')})")
    if DO_IT.search(low) and not support_context:
        return GateResult("none", "'do it' without a support topic: read with the conversation state")
    if INSTRUCTION.search(t):
        if ACCOUNT_READ.search(low) and not HOW_DO_I.match(low):
            return GateResult("action", "question about the customer's own account data (answered with tools)")
        if AMOUNT.search(low) and not HOW_DO_I.match(low):
            # "Can I pay my EFL bill and still have $100 left?", "What is the fee for sending $50?": a question about
            # a specific amount is answered exactly by the account tools (fees, affordability), not by an FAQ.
            return GateResult("action", "question about a specific amount: answered with the account tools")
        return GateResult("instruction", "asks how something works or how to do it (instructions, not an action)")
    if ACTION.search(t) or ACCOUNT_READ.search(low):
        return GateResult("action", "imperative request for a financial action or the customer's own data")
    if active_task:
        return GateResult("none", "short reply inside an active task")
    if classifier_intent == "HELP_SUPPORT" and classifier_accepted:
        return GateResult("instruction", "the intent classifier accepted HELP_SUPPORT", source="classifier")
    if support_context and len(re.findall(r"[a-z']+", low)) <= 12 and not ACTION.search(t) and not GREETING_ONLY.match(t):
        # A follow-up such as "and the fees?" or "what about the minimum balance" in a support conversation
        return GateResult("instruction", "short follow-up in a support conversation", source="context")
    return GateResult("none", "no support pattern")
