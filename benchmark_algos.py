"""Standalone demonstrations and empirical runtime benchmarks for Ambag's three core algorithms:
1. Fuzzy Task Matching (bot_nlp.task_similarity / match_task_candidate)
2. Iterative DFS Cycle Detection (bot_main._creates_cycle)
3. BFS Dynamic Deadline Shifting (bot_main._shift_dependents_bfs)

Runs completely offline with no Notion, Teams, or LLM API calls.
"""

from collections import deque
from datetime import date, timedelta
import difflib
import re
import time

try:
    from bot_nlp import task_similarity as _bot_task_similarity
except Exception:
    _bot_task_similarity = None

STOP_WORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "at", "by", "with",
    "ang", "ng", "sa", "si", "ni", "kay", "mga", "yung", "ung", "na",
    "pa", "ko", "mo", "ako", "lang", "naman", "ba",
}
PREFIX_RE = re.compile(r"\b(?:mag|nag|pag|ni|na|in|ipa)-([a-z0-9]+)\b")


def _fallback_similarity(a: str, b: str) -> float:
    def norm(text: str) -> set[str]:
        cleaned = PREFIX_RE.sub(r"\1", text.lower())
        out = set()
        for w in re.findall(r"[a-z0-9]+", cleaned):
            if w in STOP_WORDS:
                continue
            for suf in ("ing", "ed", "s"):
                if w.endswith(suf) and len(w) - len(suf) >= 4:
                    w = w[:-len(suf)]
                    break
            out.add(w)
        return out

    ta, tb = norm(a), norm(b)
    if not ta or not tb:
        return 0.0
    common = len(ta & tb)
    jaccard = common / len(ta | tb)
    smaller = min(len(ta), len(tb))
    containment = 0.85 if common == smaller else 0.0
    seq = difflib.SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    return max(jaccard, containment, seq if seq >= 0.85 else 0.0)


task_similarity = _bot_task_similarity or _fallback_similarity


def find_match(name: str, titles: list[str], threshold: float = 0.75) -> tuple[str | None, float]:
    best, best_score = None, 0.0
    for title in titles:
        score = task_similarity(name, title)
        if score > best_score:
            best, best_score = title, score
    return (best if best_score >= threshold else None), round(best_score, 2)


def creates_cycle(task: str, prereq: str, parents: dict[str, list[str]]) -> bool:
    """Iterative DFS: True if making `task` depend on `prereq` closes a cycle."""
    if task == prereq:
        return True
    stack, visited = [prereq], set()
    while stack:
        current = stack.pop()
        if current == task:
            return True
        if current not in visited:
            visited.add(current)
            stack.extend(parents.get(current, []))
    return False


def shift_dependents(
    root: str,
    new_deadline: date,
    delta: int,
    deadlines: dict[str, date | None],
    children: dict[str, list[str]],
) -> dict[str, date]:
    """BFS outward from `root`, pushing conflicting downstream deadlines layer by layer."""
    if delta <= 0:
        return {}
    current = dict(deadlines)
    current[root] = new_deadline
    shifted: dict[str, date] = {}
    visits: dict[str, int] = {}
    limit = len(deadlines) + 2
    queue = deque([(root, new_deadline, delta)])

    while queue:
        parent, parent_deadline, parent_delta = queue.popleft()
        for child in children.get(parent, []):
            visits[child] = visits.get(child, 0) + 1
            if visits[child] > limit:
                continue
            child_deadline = current.get(child)
            if child_deadline is None:
                queue.append((child, parent_deadline, parent_delta))
                continue
            if child_deadline <= parent_deadline:
                new_dl = max(
                    child_deadline + timedelta(days=parent_delta),
                    parent_deadline + timedelta(days=1),
                )
                step_delta = (new_dl - child_deadline).days
                current[child] = shifted[child] = new_dl
                queue.append((child, new_dl, step_delta))
    return shifted


def run_demos():
    print("=== 1. Fuzzy Task Matching ===")
    titles = ["sprint 1", "sprint 3", "sprint 4", "review pr", "slides", "gawin yung draft"]
    for msg in ("sprint 3 done", "ni-review na pr", "yung slides ko", "gawin yung paper"):
        match, score = find_match(msg, titles)
        print(f"  {msg!r:20} -> {match or 'no match (new task)'} [{score}]")

    print("\n=== 2. Iterative DFS Cycle Detection ===")
    parents = {"sprint 1": [], "sprint 2": [], "sprint 3": [], "sprint 4": []}
    for task, prereq in (
        ("sprint 4", "sprint 3"),
        ("sprint 3", "sprint 2"),
        ("sprint 2", "sprint 1"),
        ("sprint 1", "sprint 4"),
        ("sprint 1", "sprint 1"),
    ):
        if creates_cycle(task, prereq, parents):
            print(f"  {task} after {prereq}: REJECTED (loop)")
        else:
            parents[task].append(prereq)
            print(f"  {task} after {prereq}: accepted")

    print("\n=== 3a. BFS Deadline Shifting (Linear Chain) ===")
    deadlines = {
        "sprint 1": date(2026, 9, 25),
        "sprint 2": date(2026, 10, 9),
        "sprint 3": date(2026, 10, 16),
        "sprint 4": date(2026, 10, 26),
    }
    children = {"sprint 1": ["sprint 2"], "sprint 2": ["sprint 3"], "sprint 3": ["sprint 4"]}
    for new_date in (date(2026, 10, 2), date(2026, 10, 12)):
        delta = (new_date - deadlines["sprint 1"]).days
        shifted = shift_dependents("sprint 1", new_date, delta, deadlines, children)
        print(f"  sprint 1 -> {new_date} (+{delta}d): { {k: str(v) for k, v in shifted.items()} or 'no conflicts' }")

    print("\n=== 3b. BFS Deadline Shifting (Branching Diamond DAG) ===")
    diamond_dl = {
        "research": date(2026, 11, 24),
        "slides": date(2026, 11, 26),
        "script": date(2026, 11, 27),
        "rehearsal": date(2026, 11, 28),
        "presentation": date(2026, 11, 30),
    }
    diamond_ch = {
        "research": ["slides", "script"],
        "slides": ["rehearsal"],
        "script": ["rehearsal"],
        "rehearsal": ["presentation"],
    }
    shifted_d = shift_dependents("research", date(2026, 11, 27), 3, diamond_dl, diamond_ch)
    for k in ("slides", "script", "rehearsal", "presentation"):
        val = f"{diamond_dl[k]} -> {shifted_d[k]}" if k in shifted_d else f"{diamond_dl[k]} (unchanged)"
        print(f"  {k:14}: {val}")


def run_benchmarks(sizes=(10, 50, 200, 1000), trials=30):
    print("\n=== Empirical Runtime Benchmark (avg ms per call) ===")
    print(f"{'N (tasks)':>10} | {'Fuzzy Match (ms)':>16} | {'DFS Cycle (ms)':>14} | {'BFS Shift Chain (ms)':>20} | {'BFS Shift DAG (ms)':>18}")
    print("-" * 90)
    base = date(2026, 1, 1)

    for n in sizes:
        titles = [f"prepare module {i} report" for i in range(n)]
        query = f"nag-prepare na ng module {n - 1} report"

        # Build chain graph: task_0 -> task_1 -> ... -> task_{n-1}
        parents = {f"t{i}": ([f"t{i - 1}"] if i > 0 else []) for i in range(n)}
        children = {f"t{i}": ([f"t{i + 1}"] if i + 1 < n else []) for i in range(n)}
        dls = {f"t{i}": base + timedelta(days=i) for i in range(n)}

        # Build branching DAG (each node depends on i-1 and i-2 when i >= 2)
        dag_children: dict[str, list[str]] = {f"t{i}": [] for i in range(n)}
        for i in range(n):
            if i + 1 < n:
                dag_children[f"t{i}"].append(f"t{i + 1}")
            if i + 2 < n:
                dag_children[f"t{i}"].append(f"t{i + 2}")

        t0 = time.perf_counter()
        for _ in range(trials):
            find_match(query, titles)
        fuzzy_ms = (time.perf_counter() - t0) * 1000 / trials

        t0 = time.perf_counter()
        for _ in range(trials):
            creates_cycle("t0", f"t{n - 1}", parents)
        dfs_ms = (time.perf_counter() - t0) * 1000 / trials

        t0 = time.perf_counter()
        for _ in range(trials):
            shift_dependents("t0", base + timedelta(days=5), 5, dls, children)
        bfs_chain_ms = (time.perf_counter() - t0) * 1000 / trials

        t0 = time.perf_counter()
        for _ in range(trials):
            shift_dependents("t0", base + timedelta(days=5), 5, dls, dag_children)
        bfs_dag_ms = (time.perf_counter() - t0) * 1000 / trials

        print(f"{n:>10} | {fuzzy_ms:>16.3f} | {dfs_ms:>14.3f} | {bfs_chain_ms:>20.3f} | {bfs_dag_ms:>18.3f}")


if __name__ == "__main__":
    run_demos()
    run_benchmarks()
