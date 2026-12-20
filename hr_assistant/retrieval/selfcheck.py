"""第 1 步自检：条款切分 + BM25 检索。运行方式（在 hr_assistant 目录下）：
    python -m retrieval.selfcheck
对每条测试问题打印 Top-3 命中条款，并校验预期条款是否在 Top-3 内。
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_PATH = BASE_DIR / "data" / "hr_policy_zh.md"

CASES: list[tuple[str, str, str]] = [
    # (测试问题, 预期条款号, 说明)
    ("年假一共有几天，按什么标准给", "第五条", "年假天数标准"),
    ("年假没有休完可以结转到明年吗", "第八条", "跨年结转"),
    ("未休年假折算成工资怎么算", "第九条", "未休年假补偿"),
    ("病假工资怎么计算", "第十三条", "病假工资"),
    ("请病假超过两天需要提供什么证明", "第十二条", "病假证明"),
    ("试用期员工有年假吗", "第四条", "享受条件"),
    ("迟到多次会怎么扣钱", "第二十三条", "迟到与早退"),
    ("连续旷工几天公司可以解除劳动合同", "第二十四条", "旷工"),
    ("加班可以调休吗，多久内要休完", "第二十六条", "加班与调休"),
    ("婚假有几天", "第十七条", "婚假"),
    ("育儿假每年多少天", "第十九条", "育儿假"),
    ("请假超过5天要谁批", "第二十八条", "审批权限"),
    ("忘记打卡怎么办", "第二十二条", "打卡与补卡"),
    ("事假一年最多能请几天，扣不扣工资", "第十五条", "事假"),
]


def main() -> int:
    sys.path.insert(0, str(BASE_DIR))
    from retrieval import PolicyRetriever, load_policy

    chunks = load_policy(POLICY_PATH)
    retriever = PolicyRetriever(chunks)
    print(f"政策条款数：{len(chunks)}（{chunks[0].doc_id}，{chunks[0].doc_title}）\n")

    passed = 0
    for query, expected_no, note in CASES:
        hits = retriever.search(query, top_k=3)
        ranks = {h.chunk.article_no: i + 1 for i, h in enumerate(hits)}
        ok = expected_no in ranks
        passed += int(ok)
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] {note}：{query}")
        for i, h in enumerate(hits, 1):
            mark = " <-- 预期" if h.chunk.article_no == expected_no else ""
            print(f"    {i}. {h.chunk.article_no} {h.chunk.article_title}  score={h.score:.3f}{mark}")
        if not ok:
            print(f"    预期 {expected_no} 未进入 Top-3")
        print()

    print(f"通过 {passed}/{len(CASES)}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
