"""HybriLite 快速上手（中文版）— 15 行代码实现本地 AI Agent 混合记忆检索。"""

import sys
import tempfile
from pathlib import Path
import hybrilite


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    db_path = Path(tempfile.gettempdir()) / "hybrilite_demo_zh.hdb"
    if db_path.exists():
        db_path.unlink()

    with hybrilite.open(db_path, dim=4, quantize="int8") as db:
        db.upsert(
            id="mem_1",
            text="用户擅长 Python 和 C99，偏好零依赖的单文件高性能开源工具。",
            vector=[0.9, 0.2, 0.1, 0.0],
            meta={"role": "profile", "topic": "tech", "priority": 5},
        )
        db.upsert(
            id="mem_2",
            text="修复了 getUserMemory_v2 在本地混合检索时的内存对齐问题。",
            vector=[0.5, 0.8, 0.2, 0.1],
            meta={"role": "log", "topic": "tech", "priority": 3},
        )
        db.upsert(
            id="mem_3",
            text="周末采购清单：手冲咖啡豆和燕麦奶。",
            vector=[0.0, 0.1, 0.9, 0.4],
            meta={"role": "note", "topic": "life", "priority": 1},
        )

        hits = db.search(
            query="本地 混合检索 Python C99",
            vector=[0.85, 0.35, 0.1, 0.0],
            where={"topic": "tech", "priority": {"$gte": 3}},
            mode="rrf",
            alpha=0.5,
            half_life_days=30,
            top_k=3,
        )

        print(f"数据库状态: {db.stats()}")
        for hit in hits:
            print(f"[{hit.id}] score={hit.score:.4f} (bm25={hit.bm25_score:.2f}, vec={hit.vector_score:.2f}) -> {hit.text}")

    db_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
