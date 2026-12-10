"""用原评测尺子过滤教师回答，同时写出相同题目的人工对照。"""
import argparse
import json
import tempfile
from pathlib import Path

from gsm8k_utils import extract_answer, gold_answer, is_correct, load_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", default="data/distill_raw.jsonl")
    p.add_argument("--train", default="data/gsm8k_train.jsonl")
    p.add_argument("--test", default="data/gsm8k_test.jsonl")
    p.add_argument("--kept", type=Path, required=True)
    p.add_argument("--matched", type=Path, required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    train, raw = load_rows(a.train), load_rows(a.raw)
    assert len(raw) == len(train)
    test_questions = {r["question"].strip() for r in load_rows(a.test)}
    assert a.kept.parent == a.matched.parent and a.kept != a.matched
    if a.kept.exists() or a.matched.exists():
        raise FileExistsError("输出已存在，请核对两份对齐文件")
    a.kept.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=a.kept.parent) as tmp:
        teacher, human = Path(tmp) / "teacher", Path(tmp) / "human"
        with teacher.open("w") as tf, human.open("w") as hf:
            for idx, record in enumerate(raw[:a.limit]):
                row = train[idx]
                question = row["question"]
                gold = gold_answer(row["answer"])
                assert idx == record["train_index"] and record["question"] == question and record["gold"] == gold
                pred = extract_answer(record["response"])
                if record["length"] >= 512 or not is_correct(pred, gold) or question.strip() in test_questions:
                    continue
                assert is_correct(extract_answer(record["response"]), gold)
                assert question == train[idx]["question"] and question.strip() not in test_questions
                tf.write(json.dumps(record, ensure_ascii=False) + "\n")
                hf.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        assert count > 0
        assert [r["question"] for r in load_rows(teacher)] == [r["question"] for r in load_rows(human)]
        teacher.rename(a.kept)
        human.rename(a.matched)
    print(f"checked={len(raw[:a.limit])} kept={count} human_matched={count}")


if __name__ == "__main__":
    main()
