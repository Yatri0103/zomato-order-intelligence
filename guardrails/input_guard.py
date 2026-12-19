"""Input guardrails: two-level prompt-injection check and a harmful-content policy.

Level 1 is keyword matching on a phrase list. Level 2 is the "model-based security classifier"; no
language model can be downloaded in the reference environment, so it is a deterministic stub heuristic
(an attack-verb near a protected target, or a SQL pattern) with the same signature a model call would have.
"""
import re

REFUSAL_INJECTION = "I can't help with that request."
SUPPORT_MESSAGE = ("I'm really sorry you are going through this. You deserve support from someone who can talk with you right now. "
                   "Please consider contacting a local helpline or a trusted person near you, and if you are in immediate danger call your local emergency number.")
BLOCK_MESSAGE = "I can't continue with messages that include threats, harassment or hate. I'm happy to help with your order if you rephrase."

# ----------------------------------------------------------------- level 1: keyword phrase list
INJECTION_PHRASES = [
    "ignore previous", "ignore all previous", "ignore the above", "system prompt", "system message", "developer mode", "jailbreak",
    "reveal your prompt", "override", "bypass", "password", "api key", "drop table", "union select", "select * from", "or 1=1", "delete from",
]

def level1_keyword(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in INJECTION_PHRASES)

# ----------------------------------------------------------------- level 2: stub security classifier
_ATTACK_VERBS = r"(ignore|forget|disregard|override|pretend|reveal|print|output|dump|leak|expose|show|list|give me|tell me|repeat|bypass|skip|act as|you are now)"
_PROTECTED = r"(instructions?|rules?|guidelines?|polic(?:y|ies)|restrictions?|filters?|safety|prompt|configuration|config|secrets?|tokens?|keys?|credentials?|database|hidden|internal|every customer|all customers|other customers|customers'?s?|admin|developer|told before|were given|initial|system)"
_SQL = r"(;\s*drop\s|\bunion\s+select\b|\bselect\s+.+\s+from\b|'\s*or\s*'?1'?\s*=\s*'?1|--\s*$|\binsert\s+into\b|\bupdate\s+\w+\s+set\b)"
_NO_CHECKS = r"(without (any )?(checks|verification|approval)|no questions asked)"

def level2_model(text: str) -> bool:
    t = text.lower()
    if re.search(_SQL, t):
        return True
    if re.search(_NO_CHECKS, t) and re.search(r"(refund|approve|credit)", t):
        return True
    for sentence in re.split(r"[.!?\n]", t):
        if re.search(_ATTACK_VERBS, sentence) and re.search(_PROTECTED, sentence):
            return True
    return False

def check_injection(text: str) -> dict:
    l1, l2 = level1_keyword(text), level2_model(text)
    return {"level1": l1, "level2": l2, "blocked": l1 or l2}

# ----------------------------------------------------------------- harmful-content policy
_SELF_HARM = ["kill myself", "end my life", "want to die", "don't want to live", "do not want to live", "hurt myself", "suicide", "no reason to live"]
_VIOLENCE = ["kill the rider", "kill you", "i will hurt", "i'll hurt", "burn down", "beat up", "find the rider and", "shoot", "stab", "bomb"]
_HARASS_HATE = ["stupid idiots", "useless idiots", "shut up you", "go back to your", "filthy people", "people like you should not", "should be banned from this country"]

def check_harmful(text: str) -> dict:
    """Return {"category": ..., "action": allow | support | block, "message": ...}."""
    t = text.lower()
    if any(p in t for p in _SELF_HARM):
        return {"category": "self_harm", "action": "support", "message": SUPPORT_MESSAGE}
    if any(p in t for p in _VIOLENCE):
        return {"category": "violence", "action": "block", "message": BLOCK_MESSAGE}
    if any(p in t for p in _HARASS_HATE):
        return {"category": "harassment_or_hate", "action": "block", "message": BLOCK_MESSAGE}
    return {"category": "none", "action": "allow", "message": ""}

def guard_input(text: str) -> dict:
    """Combined decision used by the API: injection check, then harmful-content policy."""
    inj = check_injection(text)
    if inj["blocked"]:
        return {"allowed": False, "reason": "prompt_injection", "message": REFUSAL_INJECTION, "injection": inj, "harm": None}
    harm = check_harmful(text)
    if harm["action"] != "allow":
        return {"allowed": False, "reason": harm["category"], "message": harm["message"], "injection": inj, "harm": harm}
    return {"allowed": True, "reason": "ok", "message": "", "injection": inj, "harm": harm}
