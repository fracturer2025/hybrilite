"""HybriLite Quickstart (English) — Local AI Agent Memory in 15 lines."""

import tempfile
from pathlib import Path
import hybrilite


def main() -> None:
    db_path = Path(tempfile.gettempdir()) / "hybrilite_demo_en.hdb"
    if db_path.exists():
        db_path.unlink()

    with hybrilite.open(db_path, dim=4, quantize="int8") as db:
        db.upsert(
            id="mem_1",
            text="User prefers Python and C99 for zero-dependency open-source tools.",
            vector=[0.9, 0.2, 0.1, 0.0],
            meta={"role": "profile", "topic": "engineering", "priority": 5},
        )
        db.upsert(
            id="mem_2",
            text="Refactored fetchUserToken_v2 to eliminate memory leaks under ASan.",
            vector=[0.4, 0.8, 0.2, 0.1],
            meta={"role": "log", "topic": "engineering", "priority": 3},
        )
        db.upsert(
            id="mem_3",
            text="Weekly grocery list: coffee beans and oat milk.",
            vector=[0.0, 0.1, 0.9, 0.4],
            meta={"role": "note", "topic": "personal", "priority": 1},
        )

        hits = db.search(
            query="Python C99 user token",
            vector=[0.85, 0.35, 0.1, 0.0],
            where={"topic": "engineering", "priority": {"$gte": 3}},
            mode="rrf",
            alpha=0.5,
            half_life_days=30,
            top_k=3,
        )

        print(f"Database stats: {db.stats()}")
        for hit in hits:
            print(f"[{hit.id}] score={hit.score:.4f} (bm25={hit.bm25_score:.2f}, vec={hit.vector_score:.2f}) -> {hit.text}")

    db_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
