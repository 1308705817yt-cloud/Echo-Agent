"""图只推进一个显式节点。节点返回下一步或终止决定，由执行器统一提交。"""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, TypedDict

from langgraph.graph import StateGraph, START, END

from .common import Blocked
from .runtime import Run
from .state import Decision, FinalResult, Turn


class State(TypedDict):
    turn: Turn
    run: Run


@dataclass(frozen=True)
class Node:
    label: str
    handle: Callable[[Turn], str | Decision]
    writes: bool = False


def compile_flow(store, nodes, on_blocked, respond, before_checkpoint):
    def worker(name, node):
        def step(state):
            t, run = state["turn"], state["run"]
            run.current = name
            with store.transaction() if node.writes else nullcontext():
                if len(t.execution.route) >= t.execution.max_steps:
                    t.degrade()
                    transition = Decision("limit", "blocked")
                else:
                    t.execution.route.append(name)
                    try:
                        transition = node.handle(t)
                    except Blocked as exc:
                        transition = on_blocked(t, name, exc)
                if isinstance(transition, Decision):
                    answer = respond(t.response_input(), deepcopy(transition))
                    t.result = FinalResult(answer, transition.outcome, tuple(t.evidence.sources))
                    t.execution.next_node = "finalize"
                elif transition in nodes:
                    t.execution.next_node = transition
                else:
                    raise ValueError(f"无效的节点转换 {name} -> {transition}")
                with store.transaction() as db:
                    before_checkpoint(db, t)
                    run.checkpoint(db, t)
            return {"turn": t}
        return step

    def next_node(state):
        node = state["turn"].execution.next_node
        return END if node == "finalize" else node

    graph = StateGraph(State)
    graph.add_node("supervisor", lambda state: {})
    graph.add_edge(START, "supervisor")
    for name, node in nodes.items():
        graph.add_node(name, worker(name, node))
        graph.add_edge(name, "supervisor")
    graph.add_conditional_edges("supervisor", next_node, {k: k for k in [*nodes, END]})
    return graph.compile()
