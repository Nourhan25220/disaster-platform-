"""End-to-end smoke test (no API key needed):  python tests/smoke_test.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src import comparison, knowledge_graph  # noqa: E402
from src.disaster_explorer import FACETS  # noqa: E402
from src.engine import Engine  # noqa: E402

SAMPLE_QUERIES = Path(__file__).with_name("sample_queries.txt").read_text().strip().splitlines()


def main():
    e = Engine()
    assert len(e.docs) == 40, len(e.docs)
    assert len({d.doc_id for d in e.docs}) == 40
    cats = {d.category for d in e.docs}
    assert cats == set(config.CATEGORY_NAMES), cats
    assert e.search("") == [] and e.search("   ") == []
    for q in SAMPLE_QUERIES:
        for m in ("keyword", "semantic", "hybrid"):
            r = e.search(q, m, 5)
            assert r and len(r) <= 5, (q, m)
            assert r == e.search(q, m, 5), "results must be reproducible"
    top = e.search("how do hurricanes form", "semantic", 1)[0]["doc"]
    assert top.category == "Hurricanes & Tornadoes", top.title
    for cat in config.CATEGORY_NAMES:
        for f in FACETS:
            assert e.facet_map[cat].get(f), f"missing facet {f} for {cat}"
    assert not comparison.compare(e.facet_map, "Floods", "Wildfires").empty
    assert len(e.triples) > 50
    knowledge_graph.figure(e.triples[e.triples.Disaster == "Floods"])
    r = e.rag.answer("What should I do during a flood?")
    assert r.passages and r.mode in ("llm", "retrieval-only"), r.mode
    r = e.rag.answer("What is the best pizza topping?")
    assert r.mode == "insufficient", (r.mode, [p["semantic"] for p in r.passages])
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
