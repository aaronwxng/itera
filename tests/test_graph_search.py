import json
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from itera import Example, optimize
from itera.graph import PLAN_FIRST, RETRY, Graph, Node
from itera.graph_search import graph_mutations


def test_each_edit_has_an_inverse_and_preserves_limits():
    start = replace(RETRY, max_transitions=6, plan_tokens=32)
    planned, single = graph_mutations(start)
    combined = replace(PLAN_FIRST, max_transitions=6, plan_tokens=32)
    assert planned.nodes == (PLAN_FIRST.nodes[0], *RETRY.nodes)
    assert single.nodes == PLAN_FIRST.nodes[1:]
    assert graph_mutations(planned)[1] == combined
    assert graph_mutations(single)[0] == combined
    space = {start, planned, single, combined}
    assert len(space) == 4
    for graph in space:
        edits = graph_mutations(graph)
        assert len(set(edits)) == 2
        for index, neighbor in enumerate(edits):
            assert neighbor in space and neighbor != graph
            assert graph_mutations(neighbor)[index] == graph
            assert (neighbor.max_transitions, neighbor.plan_tokens) == (6, 32)


def test_custom_branch_cannot_be_silently_replaced():
    custom = Graph(
        (Node("draft", "generate", "check"), Node("check", "verify", "submit", "draft"))
    )
    with pytest.raises(ValueError, match="canonical"):
        graph_mutations(custom)


def test_integration_with_optimizer_uses_both_edits():
    planned, single = graph_mutations(RETRY)
    # A synthetic objective exercises traversal, independent of benchmark scores.
    result = optimize(
        agent=lambda task, graph: tuple(n.action for n in graph.nodes),
        benchmark=[Example("fixture", ("plan", "generate", "verify"))],
        evaluator=lambda actions, expected: -len(set(actions) ^ set(expected)),
        search_space=[RETRY, planned, single, PLAN_FIRST],
        neighbors=graph_mutations,
        budget=4,
    )
    assert result.best_config == PLAN_FIRST
    assert len(result.scores) == 4
    assert [d.candidate for d in result.decisions if d.accepted] == [
        planned,
        PLAN_FIRST,
    ]


def test_pilot_replay_rejects_missing_or_invalid_measurements(monkeypatch, tmp_path):
    benchmarks = Path(__file__).parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(benchmarks))
    compare = run_path(str(benchmarks / "compare_graphs.py"))["compare"]
    report = benchmarks / "graph-pilot.jsonl"
    summary = compare(report)
    assert summary == json.loads((benchmarks / "graph-comparison.json").read_text())
    header, *rows = report.read_text().splitlines()
    assert len(rows) == 40
    assert all("text" not in call for row in rows for call in json.loads(row)["calls"])
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("\n".join([header, *rows[:-1]]))
    with pytest.raises(ValueError, match="complete paired"):
        compare(invalid)
    first = json.loads(rows[0])
    first["calls"][0]["output_tokens"] = 513
    invalid.write_text("\n".join([header, json.dumps(first), *rows[1:]]))
    with pytest.raises(ValueError, match="token accounting"):
        compare(invalid)
