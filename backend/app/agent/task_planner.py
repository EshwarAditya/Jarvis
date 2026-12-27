"""HuggingGPT-inspired 4-stage DAG task planner + EasyTool concise tool instruction formatter.

Adapted from Microsoft JARVIS (`hugginggpt/` + `easytool/`):
1. Task Planning: decompose compound requests into `{id, task, dep, args}` DAG nodes.
2. Tool Selection: match each subtask to the best registered TITAN tool.
3. Dependency Execution: run topologically with `<GENERATED>-{id}` result substitution.
4. Response Synthesis: summarize all step outcomes concisely.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


_PLACEHOLDER_RE = re.compile(r"<GENERATED>-(\d+)")
_SPLIT_RE = re.compile(r"\s+(?:and\s+then|then|after\s+that|and\s+also)\s+|;\s*|\s*,\s+then\s+", re.I)


@dataclass
class TaskNode:
    id: int
    task: str
    description: str
    dep: List[int] = field(default_factory=lambda: [-1])
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskPlan:
    original_request: str
    nodes: List[TaskNode]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request": self.original_request,
            "summary": self.summary,
            "tasks": [
                {"id": n.id, "task": n.task, "description": n.description, "dep": n.dep, "args": n.args}
                for n in self.nodes
            ],
        }


def _select_tool_for_clause(clause: str) -> tuple[str, Dict[str, Any]]:
    low = clause.strip().lower()
    if any(k in low for k in ("read browser", "read chrome", "on this page", "what is on my chrome")):
        return "read_browser_screen", {"question": clause.strip()}
    if any(k in low for k in ("new tab", "open tab")):
        return "browser_control", {"action": "new_tab"}
    if "close tab" in low:
        return "browser_control", {"action": "close_tab"}
    if "list tabs" in low:
        return "browser_control", {"action": "list_tabs"}
    if any(k in low for k in ("what is on my screen", "look at my screen", "take screenshot", "analyze screen")):
        return "take_screenshot", {"prompt": clause.strip()}
    if any(k in low for k in ("list files", "show files")):
        return "list_files", {}
    if any(k in low for k in ("search file", "find file")):
        return "search_files", {"query": clause.strip()}
    if any(k in low for k in ("read file", "open file")):
        return "open_file" if "open file" in low else "read_text_file", {"path": clause.strip()}
    if any(k in low for k in ("volume", "mute", "unmute", "louder", "quieter")):
        action = "mute" if "mute" in low else ("increase" if any(w in low for w in ("up", "louder", "increase")) else "decrease")
        return "volume_control", {"action": action}
    if any(k in low for k in ("play", "pause", "next song", "previous song", "stop music")):
        action = "next" if "next" in low else ("prev" if "prev" in low else ("stop" if "stop" in low else "play_pause"))
        return "media_control", {"action": action}
    if any(k in low for k in ("battery", "system info", "system status")):
        return "system_info", {}
    if any(k in low for k in ("show desktop", "minimize all")):
        return "window_control", {"action": "show_desktop"}
    if any(k in low for k in ("what time", "current time")):
        return "current_time", {}
    if any(k in low for k in ("search ", "google ")):
        return "search_web", {"query": clause.strip()}
    if re.search(r"\b(open|launch|start)\s+\w+", low):
        m = re.search(r"\b(?:open|launch|start)\s+(.+)$", clause.strip(), re.I)
        target = m.group(1).strip() if m else clause.strip()
        return "open_application", {"application": target.lower()}
    if re.search(r"\b(write|type|send|message|email)\b", low):
        return "general_action", {"instruction": clause.strip()}
    return "conversational", {"text": clause.strip()}


def plan_request(request_text: str) -> TaskPlan:
    """Stage 1 & 2: decompose a user request into an ordered DAG with tool selection."""
    raw = (request_text or "").strip()
    if not raw:
        return TaskPlan("", [], "Empty request.")

    clauses = [c.strip() for c in _SPLIT_RE.split(raw) if c.strip()]
    if not clauses:
        clauses = [raw]

    nodes: List[TaskNode] = []
    for idx, clause in enumerate(clauses):
        tool_name, args = _select_tool_for_clause(clause)
        dep = [-1] if idx == 0 else [idx - 1]
        nodes.append(TaskNode(id=idx, task=tool_name, description=clause, dep=dep, args=args))

    summary = f"Planned {len(nodes)} sequential task(s): " + " -> ".join(n.task for n in nodes)
    return TaskPlan(original_request=raw, nodes=nodes, summary=summary)


def _substitute_placeholders(value: Any, results: Dict[int, Any]) -> Any:
    if isinstance(value, str):
        def _rep(match: re.Match[str]) -> str:
            dep_id = int(match.group(1))
            return str(results.get(dep_id, match.group(0)))
        return _PLACEHOLDER_RE.sub(_rep, value)
    if isinstance(value, dict):
        return {k: _substitute_placeholders(v, results) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_placeholders(v, results) for v in value]
    return value


def topological_order(nodes: List[TaskNode]) -> List[TaskNode]:
    """Return DAG execution order or raise ValueError if a dependency cycle exists."""
    by_id = {n.id: n for n in nodes}
    ordered: List[TaskNode] = []
    visited: set[int] = set()
    visiting: set[int] = set()

    def _visit(node_id: int) -> None:
        if node_id in visited:
            return
        if node_id in visiting:
            raise ValueError(f"Cycle detected in task DAG at task id {node_id}")
        visiting.add(node_id)
        node = by_id[node_id]
        for dep_id in node.dep:
            if dep_id != -1 and dep_id in by_id:
                _visit(dep_id)
        visiting.remove(node_id)
        visited.add(node_id)
        ordered.append(node)

    for n in nodes:
        _visit(n.id)
    return ordered


def execute_plan(
    plan: TaskPlan,
    runner: Callable[[TaskNode, Dict[str, Any]], Any],
) -> Dict[str, Any]:
    """Stage 3 & 4: execute DAG nodes in topological order with `<GENERATED>-{id}` passing."""
    ordered = topological_order(plan.nodes)
    results: Dict[int, Any] = {}
    trace: List[Dict[str, Any]] = []

    for node in ordered:
        resolved_args = _substitute_placeholders(node.args, results)
        try:
            out = runner(node, resolved_args)
            results[node.id] = out
            trace.append({"id": node.id, "task": node.task, "status": "ok", "output": out})
        except Exception as exc:
            trace.append({"id": node.id, "task": node.task, "status": "failed", "error": str(exc)})
            return {
                "success": False,
                "completed": len([t for t in trace if t["status"] == "ok"]),
                "total": len(ordered),
                "trace": trace,
                "summary": f"Stopped at step {node.id} ({node.task}): {exc}",
            }

    return {
        "success": True,
        "completed": len(trace),
        "total": len(ordered),
        "trace": trace,
        "summary": f"Completed {len(trace)}/{len(ordered)} planned task(s).",
    }


def format_concise_tool_instructions(tools: Dict[str, Any]) -> List[Dict[str, Any]]:
    """EasyTool-style concise 1-line tool cards to cut token usage and improve tool selection."""
    cards: List[Dict[str, Any]] = []
    for name, tool_cls in sorted(tools.items()):
        try:
            inst = tool_cls() if isinstance(tool_cls, type) else tool_cls
            schema = getattr(inst, "input_schema", {}) or {}
            desc = str(getattr(inst, "description", "")).strip().splitlines()[0][:140]
            required = list(schema.get("required") or [])
            props = list((schema.get("properties") or {}).keys())
            cards.append({
                "name": name,
                "summary": desc,
                "required": required,
                "params": props,
            })
        except Exception:
            cards.append({"name": name, "summary": "", "required": [], "params": []})
    return cards
