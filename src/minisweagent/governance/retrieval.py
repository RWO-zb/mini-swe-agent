"""BM25 retrieval over successful trajectory summaries, once per planned group."""

import json
import math
import re
from collections import Counter
from pathlib import Path

STOP = set(
    "a an and are as at be by can for from if in into is it of on or that the their this to was when where which "
    "with without would should will then how before after instead must not only use used trigger action boundaries".split()
)


def terms(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [word for word in re.findall(r"[a-z]{2,}", text.lower()) if word not in STOP]


def query_text(entry: dict) -> str:
    text = entry["text"]
    fields = re.findall(r"\*\*(?:Trigger|Action):\*\*\s*(.*)", text, re.I)
    return " ".join(fields) if fields else text


class BehaviorIndex:
    def __init__(self, path: Path, top_k: int = 10):
        self.top_k = top_k
        self.rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.docs = [Counter(terms(" ".join(r[k] for k in ("context", "mechanism", "strategy")))) for r in self.rows]
        df = Counter(term for doc in self.docs for term in doc)
        self.idf = {t: math.log1p((len(self.docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.avg_len = sum(d.total() for d in self.docs) / max(1, len(self.docs)) or 1

    def search(self, sources: list[dict]) -> list[dict]:
        query = set(terms(" ".join(query_text(e) for s in sources for e in [s, *s.get("supporting_entries", [])])))
        excluded = {s["task_id"] for s in sources}
        ranked = []
        for i, (row, doc) in enumerate(zip(self.rows, self.docs)):
            if row["task_id"] in excluded:
                continue
            norm = 1.5 * (0.25 + 0.75 * doc.total() / self.avg_len)
            score = math.fsum(self.idf[t] * doc[t] * 2.5 / (doc[t] + norm) for t in query.intersection(doc))
            if score:
                ranked.append((score, i))

        first, extra = [], []
        seen = set()
        for score, i in sorted(ranked, key=lambda pair: -pair[0]):
            row = self.rows[i]
            target = extra if row["task_id"] in seen else first
            seen.add(row["task_id"])
            target.append((score, i))
            if len(first) == self.top_k:
                break
        return [
            dict(
                self.rows[i],
                original_behavior_id=self.rows[i]["behavior_id"],
                behavior_id=f"C{i + 1:04}",
                score=round(score, 4),
            )
            for score, i in (first + extra)[: self.top_k]
        ]
