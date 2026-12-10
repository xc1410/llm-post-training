"""统计含完整非空 boxed 答案且未写满生成上限的占比。"""
import argparse
import json
import re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+")
    p.add_argument("--count", type=int, default=1319)
    a = p.parse_args()
    for path in a.paths:
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        assert len(rows) == a.count > 0
        valid = 0
        for row in rows:
            boxes = re.findall(r"\\boxed\{([^{}]*)\}", row["response"])
            valid += row["length"] < 512 and any(box.strip() for box in boxes)
        print(f"{path} valid={valid}/{len(rows)} rate={valid/len(rows):.3%}")


if __name__ == "__main__":
    main()
