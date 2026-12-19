import math

EPS = 1e-9


class TooManyNodes(Exception):
    pass


def reduce_dominated(c, t):
    n, m = len(c), len(c[0])
    keep = [[True] * m for _ in range(n)]
    for i in range(n):
        s = min(range(m), key=lambda j: (c[i][j], t[i][j]))
        for j in range(m):
            if j != s and c[i][j] >= c[i][s] and t[i][j] >= t[i][s]:
                keep[i][j] = False
    return keep


def min_times(t, keep):
    return [min(t[i][j] for j in range(len(t[i])) if keep[i][j]) for i in range(len(t))]


def reduce_by_time(t, keep, tz):
    mins = min_times(t, keep)
    total = sum(mins)
    new = [row[:] for row in keep]
    for r in range(len(t)):
        for j in range(len(t[r])):
            if keep[r][j] and total - mins[r] + t[r][j] > tz + EPS:
                new[r][j] = False
    return new


def branch_and_bound(c, t, keep, tz, limit=5000):
    n = len(c)
    opts = [[j for j in range(len(c[i])) if keep[i][j]] for i in range(n)]
    minc = [min(c[i][j] for j in opts[i]) for i in range(n)]
    mint = [min(t[i][j] for j in opts[i]) for i in range(n)]
    nodes = []
    best = {"cost": math.inf, "time": None, "plan": None, "node": None}

    def add(parent, level, node, vc, vt, status):
        if len(nodes) >= limit:
            raise TooManyNodes()
        nodes.append({"id": len(nodes), "parent": parent, "task": level, "node": node,
                      "vc": vc, "vt": vt, "status": status})
        return len(nodes) - 1

    def go(pid, level, plan, cost, time):
        if level == n:
            if cost < best["cost"] - EPS:
                best.update(cost=cost, time=time, plan=plan, node=pid)
            return
        rest_c = sum(minc[level + 1:])
        rest_t = sum(mint[level + 1:])
        children = []
        for j in opts[level]:
            vc = cost + c[level][j] + rest_c
            vt = time + t[level][j] + rest_t
            children.append((vc, vt, j))
        children.sort()
        ids = []
        for vc, vt, j in children:
            status = "time" if vt > tz + EPS else "open"
            ids.append(add(pid, level + 1, j + 1, vc, vt, status))
        for (vc, vt, j), nid in zip(children, ids):
            if nodes[nid]["status"] == "time":
                continue
            if vc >= best["cost"] - EPS:
                nodes[nid]["status"] = "cut"
                continue
            nodes[nid]["status"] = "solution" if level + 1 == n else "branched"
            go(nid, level + 1, plan + [j + 1], cost + c[level][j], time + t[level][j])

    root = add(None, 0, None, sum(minc), sum(mint), "branched")
    go(root, 0, [], 0, 0)

    if best["node"] is not None:
        k = best["node"]
        while k is not None:
            nodes[k]["path"] = True
            k = nodes[k]["parent"]
    return best, nodes


def tree_dot(nodes, n):
    fmt = lambda x: f"{x:g}"
    lines = ["digraph G {", "rankdir=TB;", 'node [shape=record, fontname="Arial", fontsize=11];',
             'edge [fontname="Arial", fontsize=9];']
    for level in range(n + 1):
        name = "Начало" if level == 0 else f"Задача {level}"
        lines.append(f'l{level} [shape=plaintext, label="{name}"];')
    lines.append(" -> ".join(f"l{k}" for k in range(n + 1)) + " [style=invis];" if n else "")
    for nd in nodes:
        style = 'style=filled, fillcolor="#d9d9d9"' if nd.get("path") else "style=solid"
        if nd["status"] == "time":
            style = 'style=dashed, color="#d62728", fontcolor="#d62728"'
        elif nd["status"] == "cut" and not nd.get("path"):
            style = 'style=dashed, color="#888888"'
        lines.append(f'n{nd["id"]} [label="{fmt(nd["vc"])}|{fmt(nd["vt"])}", {style}];')
        lines.append(f'{{rank=same; l{nd["task"]}; n{nd["id"]};}}')
        if nd["parent"] is not None:
            lines.append(f'n{nd["parent"]} -> n{nd["id"]} [label="узел {nd["node"]}"];')
    lines.append("}")
    return "\n".join(lines)
