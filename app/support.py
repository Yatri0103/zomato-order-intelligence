"""The support assistant used by /support/ask: input guard -> retrieval -> similarity guard -> generation -> output guard."""
import json
from pathlib import Path

from app.llm import REFUSAL, get_llm
from app.rag import Retrievers
from guardrails.input_guard import guard_input
from guardrails.output_guard import guard_output

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = {"similarity_threshold": 0.30, "retriever": "hybrid"}


def load_config():
    p = ROOT / "data" / "support_config.json"
    return json.load(open(p)) if p.exists() else dict(DEFAULT_CONFIG)


class SupportAssistant:
    def __init__(self, retrievers=None):
        self.config = load_config()
        self.prompt = open(ROOT / "prompts" / "rag_answer.txt").read()
        self.llm = get_llm()
        try:
            self.retr = retrievers or Retrievers()          # None-like behaviour if the Chroma store has not been built
        except Exception as e:
            print("retrieval index unavailable (run scripts/partD_build_index.py):", repr(e)[:100])
            self.retr = None

    def ask(self, question: str) -> dict:
        decisions = {"input_guard": None, "top_dense_similarity": None, "similarity_threshold": self.config["similarity_threshold"],
                     "similarity_guard": None, "output_guard": []}
        g = guard_input(question)
        decisions["input_guard"] = {"allowed": g["allowed"], "reason": g["reason"]}
        if not g["allowed"]:
            return {"answer": g["message"], "refused": True, "sources": [], "guardrails": decisions}
        if self.retr is None:
            decisions["similarity_guard"] = "index unavailable"
            return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
        top = self.retr.dense_scored(question, 1)
        sim = top[0][1] if top else 0.0
        decisions["top_dense_similarity"] = round(sim, 4)
        if sim < self.config["similarity_threshold"]:
            decisions["similarity_guard"] = "refused (below threshold)"
            return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
        decisions["similarity_guard"] = "answered"
        ids = self.retr.get(self.config["retriever"])(question, 3)
        context = "\n".join(f"{i + 1}. {self.retr.by_id[d]['indexed']}" for i, d in enumerate(ids))
        raw = self.llm.generate(self.prompt.replace("{context}", context).replace("{question}", question))
        out = guard_output(raw)
        decisions["output_guard"] = out["changes"]
        return {"answer": out["text"], "refused": False, "sources": ids, "guardrails": decisions}
