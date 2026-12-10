"""逐题对齐两份预测，统计四种对错组合。"""
import argparse
import json
from collections import Counter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("--count", type=int, default=1319)
    a = p.parse_args()
    counts = Counter()
    with open(a.left) as lf, open(a.right) as rf:
        for left, right in zip(lf, rf, strict=True):
            lrow, rrow = json.loads(left), json.loads(right)
            assert (lrow["question"], lrow["gold"]) == (rrow["question"], rrow["gold"])
            assert isinstance(lrow["correct"], bool) and isinstance(rrow["correct"], bool)
            counts[lrow["correct"], rrow["correct"]] += 1
    assert sum(counts.values()) == a.count > 0
    print(f"left={a.left} right={a.right} n={a.count}")
    for pair, label in [((True, True), "both"), ((False, False), "neither"),
                        ((True, False), "left_only"), ((False, True), "right_only")]:
        print(label, counts[pair])


if __name__ == "__main__":
    main()
