import math
import time

import gurobipy as gp
from gurobipy import GRB

NodeId = str
Edge = tuple[NodeId, NodeId]


def _build_nodes(target: list[dict], depot: dict) -> tuple[list[NodeId], dict[NodeId, dict]]:
    nodes = ["s"]
    for t in target:
        nodes.append(f"t{t['id']}")
    nodes.append("sprime")
    
    node_data = {
        "s": {
            "p0": depot["p0"],
            "v": (0.0, 0.0),
            "tmin": 0.0,
            "tmax": 0.0,
        },
        "sprime": {
            "p0": depot["p0"],
            "v": (0.0, 0.0),
            "tmin": 0.0,
            "tmax": depot["T"],
        },
    }
    for t in target:
        node_data[f"t{t['id']}"] = {
            "p0": t["p0"],
            "v": t["v"],
            "tmin": t["tmin"],
            "tmax": t["tmax"],
        }
    return nodes, node_data

def _build_edges(nodes: list[NodeId]) -> list[Edge]:
    targets = [n for n in nodes if n not in {"s", "sprime"}]
    edges = []
    for t in targets:
        edges.append(("s", t))
    for i in targets:
        for j in targets:
            if i != j:
                edges.append((i, j))
    for t in targets:
        edges.append((t, "sprime"))
    if not targets:
        edges.append(("s", "sprime"))
    return edges


def _bounding_R(node_data: dict[NodeId, dict]) -> float:
    xs = []
    ys = []
    for data in node_data.values():
        p0x, p0y = data["p0"]
        vx, vy = data["v"]
        tmin = data["tmin"]
        tmax = data["tmax"]
        xs.extend([p0x + tmin * vx, p0x + tmax * vx])
        ys.extend([p0y + tmin * vy, p0y + tmax * vy])
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    R = math.sqrt((maxx - minx) ** 2 + (maxy - miny) ** 2)
    if R > 1:
        return R
    else:
        return 1.0


def _extract_path(edges: list[Edge], y_vals: dict[Edge, float]) -> list[NodeId]:
    next_map = {}
    for (i, j) in edges:
        if y_vals.get((i, j), 0.0) > 0.5:
            next_map[i] = j
    path = ["s"]
    current = "s"
    while current != "sprime":
        current = next_map[current]
        path.append(current)
    return path


def _node_position(node_data: dict[NodeId, dict], node: NodeId, t: float) -> tuple[float, float]:
    p0x, p0y = node_data[node]["p0"]
    vx, vy = node_data[node]["v"]
    return (p0x + t * vx, p0y + t * vy)


def solve_baseline(
    targets: list[dict],
    depot: dict,
    T: float,
    v_max: float,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    verbose: bool = False,
):
    depot = {**depot, "T": T}
    nodes, node_data = _build_nodes(targets, depot)
    edges = _build_edges(nodes)
    targets_nodes = [n for n in nodes if n not in {"s", "sprime"}]

    R = _bounding_R(node_data)

    model = gp.Model("mttsp_baseline")
    model.Params.OutputFlag = 1 if verbose else 0
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    if mip_gap is not None:
        model.Params.MIPGap = mip_gap

    y = model.addVars(edges, vtype=GRB.BINARY, name="y")
    t = model.addVars(nodes, lb=0.0, name="t")
    ltilde = model.addVars(edges, lb=0.0, name="ltilde")
    l = model.addVars(edges, lb=0.0, name="l")
    lx = model.addVars(edges, lb=-GRB.INFINITY, name="lx")
    ly = model.addVars(edges, lb=-GRB.INFINITY, name="ly")

    model.addConstr(t["s"] == 0.0)
    model.addConstr(t["sprime"] >= 0.0)
    model.addConstr(t["sprime"] <= T)

    for n in targets_nodes:
        model.addConstr(t[n] >= node_data[n]["tmin"])
        model.addConstr(t[n] <= node_data[n]["tmax"])

    for n in targets_nodes:
        model.addConstr(gp.quicksum(y[i, n] for (i, j) in edges if j == n) == 1)
        model.addConstr(gp.quicksum(y[n, j] for (i, j) in edges if i == n) == 1)

    model.addConstr(gp.quicksum(y["s", j] for (i, j) in edges if i == "s") == 1)
    model.addConstr(gp.quicksum(y[i, "sprime"] for (i, j) in edges if j == "sprime") == 1)

    for (i, j) in edges:
        p0x_i, p0y_i = node_data[i]["p0"]
        p0x_j, p0y_j = node_data[j]["p0"]
        vx_i, vy_i = node_data[i]["v"]
        vx_j, vy_j = node_data[j]["v"]
        
        model.addConstr(ltilde[i, j] == l[i, j] * y[i, j])
        
        model.addConstr(lx[i, j] == (p0x_j + t[j] * vx_j) - (p0x_i + t[i] * vx_i))
        model.addConstr(ly[i, j] == (p0y_j + t[j] * vy_j) - (p0y_i + t[i] * vy_i))

        model.addConstr(ltilde[i, j] <= v_max * (t[j] - t[i] + T * (1 - y[i, j])))
        model.addConstr(l[i, j] == ltilde[i, j] + R * (1 - y[i, j]))
        model.addQConstr(lx[i, j] * lx[i, j] + ly[i, j] * ly[i, j] <= l[i, j] * l[i, j])

    model.setObjective(gp.quicksum(ltilde[i, j] for (i, j) in edges), GRB.MINIMIZE)

    start = time.perf_counter()
    model.optimize()
    runtime = time.perf_counter() - start

    if model.Status != GRB.OPTIMAL:
        return {
            "model": model,
            "objective": float('inf') if model.Status == GRB.INFEASIBLE else model.ObjVal,
            "runtime": runtime,
            "path": None,
            "times": None,
            "node_data": node_data,
        }

    y_vals = {(i, j): y[i, j].X for (i, j) in edges}
    path = _extract_path(edges, y_vals)
    times = {n: t[n].X for n in nodes}

    return {
        "model": model,
        "objective": model.ObjVal,
        "runtime": runtime,
        "path": path,
        "times": times,
        "node_data": node_data,
    }


def solve_gcs(
    targets: list[dict],
    depot: dict,
    T: float,
    v_max: float,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    verbose: bool = False,
):
    depot = {**depot, "T": T}
    nodes, node_data = _build_nodes(targets, depot)
    edges = _build_edges(nodes)
    targets_nodes = [n for n in nodes if n not in {"s", "sprime"}]

    model = gp.Model("mttsp_gcs")
    model.Params.OutputFlag = 1 if verbose else 0
    if time_limit is not None:
        model.Params.TimeLimit = time_limit
    if mip_gap is not None:
        model.Params.MIPGap = mip_gap

    y = model.addVars(edges, vtype=GRB.BINARY, name="y")
    zt = model.addVars(edges, lb=-GRB.INFINITY, name="z_t")
    zt2 = model.addVars(edges, lb=-GRB.INFINITY, name="z_t2")
    zx = model.addVars(edges, lb=-GRB.INFINITY, name="z_x")
    zy = model.addVars(edges, lb=-GRB.INFINITY, name="z_y")
    zx2 = model.addVars(edges, lb=-GRB.INFINITY, name="z_x2")
    zy2 = model.addVars(edges, lb=-GRB.INFINITY, name="z_y2")
    lx = model.addVars(edges, lb=-GRB.INFINITY, name="lx")
    ly = model.addVars(edges, lb=-GRB.INFINITY, name="ly")
    l = model.addVars(edges, lb=0.0, name="l")

    for n in targets_nodes:
        model.addConstr(gp.quicksum(y[i, n] for (i, j) in edges if j == n) == 1)
        model.addConstr(gp.quicksum(y[n, j] for (i, j) in edges if i == n) == 1)

    model.addConstr(gp.quicksum(y["s", j] for (i, j) in edges if i == "s") == 1)
    model.addConstr(gp.quicksum(y[i, "sprime"] for (i, j) in edges if j == "sprime") == 1)

    for n in targets_nodes:
        in_edges = [(i, j) for (i, j) in edges if j == n]
        out_edges = [(i, j) for (i, j) in edges if i == n]
        model.addConstr(gp.quicksum(zt2[i, j] for (i, j) in in_edges) == gp.quicksum(zt[i, j] for (i, j) in out_edges))

    for (i, j) in edges:
        tmin_i = node_data[i]["tmin"]
        tmax_i = node_data[i]["tmax"]
        tmin_j = node_data[j]["tmin"]
        tmax_j = node_data[j]["tmax"]
        p0x_i, p0y_i = node_data[i]["p0"]
        p0x_j, p0y_j = node_data[j]["p0"]
        vx_i, vy_i = node_data[i]["v"]
        vx_j, vy_j = node_data[j]["v"]

        model.addConstr(zt[i, j] >= y[i, j] * tmin_i)
        model.addConstr(zt[i, j] <= y[i, j] * tmax_i)
        model.addConstr(zt2[i, j] >= y[i, j] * tmin_j)
        model.addConstr(zt2[i, j] <= y[i, j] * tmax_j)

        model.addConstr(zx[i, j] == y[i, j] * p0x_i + zt[i, j] * vx_i)
        model.addConstr(zy[i, j] == y[i, j] * p0y_i + zt[i, j] * vy_i)
        model.addConstr(zx2[i, j] == y[i, j] * p0x_j + zt2[i, j] * vx_j)
        model.addConstr(zy2[i, j] == y[i, j] * p0y_j + zt2[i, j] * vy_j)

        model.addConstr(lx[i, j] == zx2[i, j] - zx[i, j])
        model.addConstr(ly[i, j] == zy2[i, j] - zy[i, j])
        model.addConstr(l[i, j] <= v_max * (zt2[i, j] - zt[i, j]))
        model.addQConstr(lx[i, j] * lx[i, j] + ly[i, j] * ly[i, j] <= l[i, j] * l[i, j])

    model.setObjective(gp.quicksum(l[i, j] for (i, j) in edges), GRB.MINIMIZE)

    start = time.perf_counter()
    model.optimize()
    runtime = time.perf_counter() - start

    if model.Status != GRB.OPTIMAL:
        return {
            "model": model,
            "objective": float('inf') if model.Status == GRB.INFEASIBLE else model.ObjVal,
            "runtime": runtime,
            "path": None,
            "times": None,
            "node_data": node_data,
        }

    y_vals = {(i, j): y[i, j].X for (i, j) in edges}
    path = _extract_path(edges, y_vals)

    times = {"s": 0.0, "sprime": 0.0}
    for n in targets_nodes:
        out_edges = [(i, j) for (i, j) in edges if i == n]
        zt_sum = sum(zt[i, j].X for (i, j) in out_edges)
        y_sum = sum(y[i, j].X for (i, j) in out_edges)
        times[n] = zt_sum / max(y_sum, 1e-9)
    in_edges_sprime = [(i, j) for (i, j) in edges if j == "sprime"]
    zt2_sum = sum(zt2[i, j].X for (i, j) in in_edges_sprime)
    y_sum = sum(y[i, j].X for (i, j) in in_edges_sprime)
    times["sprime"] = zt2_sum / max(y_sum, 1e-9)

    return {
        "model": model,
        "objective": model.ObjVal,
        "runtime": runtime,
        "path": path,
        "times": times,
        "node_data": node_data,
    }


def build_trajectory(solution: dict) -> list[tuple[float, float, float]]:
    path = solution.get("path")
    times = solution.get("times")
    node_data = solution.get("node_data", {})
    if path is None or times is None:
        return []
    traj = []
    for node in path:
        t = times.get(node)
        if t is not None:
            x, y = _node_position(node_data, node, t)
            traj.append((t, x, y))
    return traj
