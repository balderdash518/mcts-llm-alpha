"""Export factors.csv (and optionally sample_values.parquet) from the frozen run outputs.

Reads only mcts-llm-alpha/results/paper_csi300/run1/search_trees.json and
mcts-llm-alpha/results/paper_csi300/ledger.jsonl; no search or LLM calls.

    python export_factors.py              # factors.csv (needs only the standard library)
    python export_factors.py --samples    # also sample_values.parquet (needs Qlib + the data)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "mcts-llm-alpha" / "results" / "paper_csi300"
sys.path.insert(0, str(HERE / "engine"))
import dsl  # noqa: E402

# Admitted factors used for the spot check, as (tree, label).
SAMPLE_NODES = [(9, "V1"), (9, "V2"), (5, "V4")]


def export_factors():
    nodes = json.loads((RUN / "run1" / "search_trees.json").read_text(encoding="utf-8"))
    created = {}
    for line in (RUN / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] == "materialized":
            created[row["details"]["node_attempt"]] = row["timestamp"]
    order = sorted(nodes, key=lambda n: created[n["attempt_id"]])
    iteration = {n["attempt_id"]: i for i, n in enumerate(order, 1)}
    node_id = {(n["tree"], n["label"]): i for i, n in enumerate(nodes)}

    rows = []
    for n in nodes:
        m = n["metrics"]
        rows.append({
            "node_id": node_id[(n["tree"], n["label"])],
            "tree_id": n["tree"],
            "parent_id": "" if n["parent"] is None else node_id[(n["tree"], n["parent"])],
            "expression": n["formula"],
            "admitted": int(n["admission"] == "入库"),
            "train_ic": m["rank_ic"],
            "train_ic_type": "RankIC, 10d (close-to-close, CSI300, 2011-01-01..2020-12-31)",
            "iteration": iteration[n["attempt_id"]],
            "qlib_expression": dsl.to_qlib(n["formula"]),
            "train_pearson_ic": m["ic"],
            "train_rank_ir": m["rank_ir"],
            "train_turnover": m["turnover"],
            "dimension": n["dimension"] or "",
            "node_label": f"T{n['tree']}-{n['label']}",
            "attempt_id": n["attempt_id"],
            "created_at_utc": created[n["attempt_id"]],
        })
    with (HERE / "factors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def export_samples(rows, provider_uri):
    import pandas as pd
    import qlib
    from qlib.data import D
    from qlib.data.ops import NpElemOperator

    def make(name, func):
        def __init__(self, feature):
            NpElemOperator.__init__(self, feature, func)
        return type(name, (NpElemOperator,), {"__init__": __init__})

    qlib.init(provider_uri=provider_uri, region="cn", kernels=1, expression_cache=None,
              dataset_cache=None, custom_ops=[make("Sin", "sin"), make("Cos", "cos"), make("Tanh", "tanh")])
    by_label = {r["node_label"]: r for r in rows}
    frames = []
    for tree, label in SAMPLE_NODES:
        row = by_label[f"T{tree}-{label}"]
        frame = D.features(D.instruments("csi300"), [row["qlib_expression"]],
                           start_time="2020-01-02", end_time="2020-03-31", freq="day")
        frame = frame.iloc[:, 0].rename("value").reset_index()
        frame.insert(0, "node_id", row["node_id"])
        frame["expression"] = row["expression"]
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)[["node_id", "expression", "datetime", "instrument", "value"]]
    out.to_parquet(HERE / "sample_values.parquet", index=False)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--provider-uri", default=str(Path.home() / ".qlib/qlib_data/cn_data_2024"))
    args = parser.parse_args()
    rows = export_factors()
    print(f"factors.csv: {len(rows)} nodes, {sum(r['admitted'] for r in rows)} admitted")
    if args.samples:
        out = export_samples(rows, args.provider_uri)
        print(out.groupby("node_id")["value"].describe())
