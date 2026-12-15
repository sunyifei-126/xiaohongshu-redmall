import json
from pathlib import Path

from redmall.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_commands(tmp_path, capsys):
    def run(cmd, **kwargs):
        args = [cmd]
        for key, value in kwargs.items():
            args.extend(["--" + key, str(value)])
        main(args)
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    fit = dict(features=EXAMPLES / "features.jsonl", tokenizer=tmp_path / "rq.pt")
    catalog = tmp_path / "sid.jsonl"
    data = EXAMPLES / "train.jsonl"
    ckpt = tmp_path / "model.pt"
    run("tokenize", **fit, catalog=catalog, data=data, epochs=1)
    run("transform", **fit, catalog=tmp_path / "again.jsonl")
    assert catalog.read_bytes() == (tmp_path / "again.jsonl").read_bytes()
    run("train", catalog=catalog, data=data, checkpoint=ckpt, epochs=1)
    aligned = tmp_path / "after.pt"
    run("align", data=data, checkpoint=ckpt, output=aligned, group=4, updates=1)
    scores = run("evaluate", checkpoint=aligned, data=EXAMPLES / "test.jsonl")[0]
    assert 0 <= scores["ndcg@5"] <= 1
    results = run("predict", checkpoint=aligned, data=EXAMPLES / "queries.jsonl", k=2)
    assert len(results) == 3 and len(results[0]["results"]) == 2
