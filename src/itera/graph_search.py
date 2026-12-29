"""A closed neighborhood of verified coding workflows."""

from dataclasses import replace

from itera.graph import PLAN_FIRST, RETRY, Graph, Node


def _nodes(plan: bool, retry: bool) -> tuple[Node, ...]:
    draft, check, fix = RETRY.nodes
    prefix = PLAN_FIRST.nodes[:1] if plan else ()
    if retry:
        return (*prefix, draft, check, fix)
    return (*prefix, draft, replace(check, on_failure="submit"))


def graph_mutations(graph: Graph) -> tuple[Graph, Graph]:
    """Toggle the planning stage or the revision branch, in that order.

    Restrict edits to canonical shapes. Never silently discard custom edges.
    """
    plan = graph.nodes[0].action == "plan"
    retry = any(node.action == "revise" for node in graph.nodes)
    if graph.nodes != _nodes(plan, retry):
        raise ValueError("Expected a canonical verified workflow")
    return (
        replace(graph, nodes=_nodes(not plan, retry)),
        replace(graph, nodes=_nodes(plan, not retry)),
    )
