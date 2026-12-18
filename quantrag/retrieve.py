import json

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from quantrag.ingest import embedder, kb_dir, tokenize

RERANK_MODEL = "BAAI/bge-reranker-base"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, arxiv_id):
        d = kb_dir(arxiv_id)
        chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        self.parents, self.children = chunks["parents"], chunks["children"]
        self.docmap = json.loads((d / "docmap.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(d / "dense.faiss"))
        self.bm25 = BM25Okapi(json.loads((d / "bm25.json").read_text(encoding="utf-8")))
        self.embed = embedder()
        from sentence_transformers import CrossEncoder

        self.reranker = CrossEncoder(RERANK_MODEL, device="cpu")

    def search(self, query, k=5, pool=30):
        q = self.embed.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)
        _, dense = self.index.search(np.asarray(q, dtype="float32"), pool)
        sparse = np.argsort(-self.bm25.get_scores(tokenize(query)))[:pool]
        fused = rrf([dense[0].tolist(), sparse.tolist()])[:pool]
        scores = self.reranker.predict([(query, self.children[i]["text"]) for i in fused])
        hits, seen = [], set()
        for i in [fused[j] for j in np.argsort(-scores)]:
            pid = self.children[i]["parent"]
            if pid not in seen:
                seen.add(pid)
                hits.append(self.parents[pid])
            if len(hits) == k:
                break
        return hits

    def outline(self):
        lines = []
        for s in self.docmap["sections"]:
            depth = 0
            p = s["parent"]
            while p:
                depth += 1
                p = next(x["parent"] for x in self.docmap["sections"] if x["id"] == p)
            sem = s["semantic"]
            lines.append(f"{'  ' * depth}{s['id']} {s['title']}: {sem['summary']} [impl: {sem['implementation_relevance']}]")
        return "\n".join(lines)


if __name__ == "__main__":
    assert rrf([[1, 2, 3], [3, 2, 9]])[:3] == [3, 2, 1]
