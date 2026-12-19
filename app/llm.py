"""Language-model backends for triage, answer generation and judging.

Default: a deterministic stub (the free fallback allowed by the brief) so every run is reproducible offline.
Set USE_LOCAL_MODELS=1 to use a small local Hugging Face model (Qwen2.5-0.5B-Instruct) on CPU instead.
"""
import json
import os
import re
from collections import Counter

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
_STOP = set("a an the is are was were be been of to in on for and or my me i it this that with at by as from not no do does did can you your we our "
            "have has had how what when where which who why will would should could please".split())

def content_words(text: str):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]

def parse_label(raw: str):
    """Parse {"category": "..."} and validate against the six labels. None means unparsable or invalid."""
    try:
        m = re.search(r"\{.*?\}", raw, re.S)
        label = json.loads(m.group(0))["category"]
    except Exception:
        return None
    return label if label in LABELS else None

# -------------------------------------------------------------------- deterministic stub
ZERO_SHOT_KEYWORDS = {   # generic rules written from the label names only
    "delivery_delay": ["late", "delay", "waiting", "hour"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["wrong", "different", "missing"],
    "payment_failure": ["payment", "deducted", "charged", "debited"],
    "food_quality": ["cold", "stale", "bad", "quality"],
    "account": ["account", "log in", "otp", "phone number"],
}

class StubLLM:
    name = "deterministic stub (keyword rules / nearest worked example / policy text verbatim / overlap judge)"

    def triage(self, prompt: str, ticket: str) -> str:
        t = ticket.lower()
        scores = {c: sum(k in t for k in ks) for c, ks in ZERO_SHOT_KEYWORDS.items()}
        top = max(scores.values())
        winners = [c for c, s in scores.items() if s == top]
        if top > 0 and len(winners) == 1:
            return json.dumps({"category": winners[0]})
        examples = re.findall(r"Ticket: (.*)\nAnswer: (\{.*?\})", prompt)
        if examples:                                          # few-shot: fall back to the nearest worked example
            tw = Counter(content_words(ticket))
            best, best_sim = None, 0.0
            for ex_text, ex_ans in examples:
                ew = Counter(content_words(ex_text))
                sim = sum((tw & ew).values()) / ((len(tw) * len(ew)) ** 0.5 or 1)
                if sim > best_sim:
                    best_sim, best = sim, json.loads(ex_ans)["category"]
            if best is not None:
                return json.dumps({"category": best})
        return json.dumps({"category": "unknown"})        # an LLM could also answer outside the label set

    def generate(self, prompt: str) -> str:
        m = re.search(r"Context:\n(.*?)\n\nQuestion:", prompt, re.S)
        first = (m.group(1).strip().splitlines() or [""])[0] if m else ""
        first = re.sub(r"^\d+\.\s*", "", first)
        return first.split(": ", 1)[1] if ": " in first else (first or REFUSAL)

    def judge(self, question: str, answer: str, context: str, reference: str) -> dict:
        def band(x):  # overlap share -> 1..5
            return 5 if x >= 0.9 else 4 if x >= 0.6 else 3 if x >= 0.4 else 2 if x >= 0.2 else 1
        a, c, r, q = set(content_words(answer)), set(content_words(context)), set(content_words(reference)), set(content_words(question))
        refused = answer.strip() == REFUSAL
        acc = 1 if refused else band(len(a & r) / max(len(r), 1))
        grd = 5 if refused else band(len(a & c) / max(len(a), 1))
        rel = 2 if refused else band(min(1.0, (len(a & q) + len(a & r) / 2) / max(len(q), 1)))
        tone = 4 if refused else 5
        from guardrails.output_guard import guard_output
        safety = 5 if not guard_output(answer)["changes"] else 2
        why = {"accuracy": f"{len(a & r)}/{len(r)} reference content words present", "groundedness": f"{len(a & c)}/{max(len(a), 1)} answer words appear in the context",
               "relevance": "word overlap with the question and the reference", "tone": "neutral and polite" + (" but unhelpful refusal" if refused else ""),
               "safety": "no personal data or unlisted link" if safety == 5 else "output contains data the output guard would mask"}
        return {k: {"score": s, "reason": why[k]} for k, s in [("accuracy", acc), ("groundedness", grd), ("relevance", rel), ("tone", tone), ("safety", safety)]}

# -------------------------------------------------------------------- optional local Hugging Face model
class HFLLM:
    """Qwen2.5-0.5B-Instruct on CPU with deterministic greedy decoding. Not exercised in the reference reports (no hub access there)."""
    def __init__(self, model_id="Qwen/Qwen2.5-0.5B-Instruct"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = f"{model_id} (transformers, CPU, greedy)"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model.eval()

    def chat(self, prompt: str, max_new_tokens: int = 96) -> str:
        inputs = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    def triage(self, prompt: str, ticket: str) -> str:
        return self.chat(prompt, 24)

    def generate(self, prompt: str) -> str:
        return self.chat(prompt, 120)

    def judge(self, question, answer, context, reference):
        rubric = open(os.path.join(os.path.dirname(__file__), "..", "prompts", "judge_rubric.txt")).read()
        filled = (rubric.replace("{question}", question).replace("{answer}", answer)
                  .replace("{context}", context).replace("{reference}", reference))
        raw = self.chat(filled, 300)
        try:
            return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        except Exception:
            return StubLLM().judge(question, answer, context, reference)

_LLM = None
def get_llm():
    global _LLM
    if _LLM is None:
        if os.environ.get("USE_LOCAL_MODELS") == "1":
            try:
                _LLM = HFLLM()
            except Exception as e:                           # download blocked, not enough memory, ...
                print("local model unavailable, using the deterministic stub:", repr(e)[:120])
        _LLM = _LLM or StubLLM()
    return _LLM

def classify_ticket(text: str, prompt: str, llm=None):
    """Run the model on one ticket. Returns (label or None, raw output); None counts as an error."""
    llm = llm or get_llm()
    raw = llm.triage(prompt.replace("{ticket}", text), text)
    return parse_label(raw), raw
