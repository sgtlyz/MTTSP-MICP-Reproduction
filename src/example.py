import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from mttsp_solvers import build_trajectory, solve_baseline, solve_gcs


def _format_path(path: list[str]) -> str:
    return " -> ".join(path)


def make_toy_case():
    targets = []
    base_positions = [
        (2.0, 6.0), (6.0, 2.0), (8.0, 7.0), (3.0, 9.0), (9.0, 3.0),
        (5.0, 8.0), (7.0, 5.0), (1.0, 4.0), (4.0, 1.0), (10.0, 6.0),
        (6.5, 9.5), (9.5, 8.0), (2.5, 2.5), (8.5, 1.5), (11.0, 4.0),
    ]
    base_velocities = [
        (0.2, -0.1), (-0.2, 0.1), (-0.1, -0.15), (0.1, -0.05), (-0.15, 0.05),
        (0.05, -0.2), (-0.1, 0.1), (0.15, 0.0), (0.0, 0.15), (-0.05, -0.1),
        (0.12, -0.08), (-0.08, -0.12), (0.06, 0.04), (-0.12, 0.06), (0.04, -0.14),
    ]
    for idx, (p0, v) in enumerate(zip(base_positions, base_velocities)):
        tmin = 1.0 + 0.1 * idx
        tmax = 8.0 + 0.2 * idx
        targets.append({"id": idx, "p0": p0, "v": v, "tmin": tmin, "tmax": tmax})

    depot = {"p0": (0.0, 0.0)}
    T = 10.0
    v_max = 5
    return targets, depot, T, v_max


def create_animation(solution, targets, T, out_file="mt_tsp_tour.gif"):
    traj = build_trajectory(solution)
    times = [t for (t, _, _) in traj]
    t_end = max(times)

    frame_count = 200
    frame_times = [t_end * k / (frame_count - 1) for k in range(frame_count)]

    node_data = solution["node_data"]

    def target_positions(t):
        xs = []
        ys = []
        for tar in targets:
            nid = f"t{tar['id']}"
            p0x, p0y = node_data[nid]["p0"]
            vx, vy = node_data[nid]["v"]
            xs.append(p0x + t * vx)
            ys.append(p0y + t * vy)
        return xs, ys

    def agent_position(t):
        for idx in range(len(traj) - 1):
            t0, x0, y0 = traj[idx]
            t1, x1, y1 = traj[idx + 1]
            if t0 <= t <= t1:
                if t1 <= t0 + 1e-9:
                    return x1, y1
                alpha = (t - t0) / (t1 - t0)
                return x0 + alpha * (x1 - x0), y0 + alpha * (y1 - y0)
        return traj[-1][1], traj[-1][2]

    all_x = [node_data[n]["p0"][0] for n in node_data]
    all_y = [node_data[n]["p0"][1] for n in node_data]
    pad = 3.0

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal", "box")
    ax.set_xlim(min(all_x) - pad, max(all_x) + pad)
    ax.set_ylim(min(all_y) - pad, max(all_y) + pad)
    ax.set_title("MT-TSP Tour")

    traj_samples = 200
    ts = np.linspace(0.0, t_end, traj_samples)
    for tar in targets:
        nid = f"t{tar['id']}"
        p0x, p0y = node_data[nid]["p0"]
        vx, vy = node_data[nid]["v"]
        tmin = node_data[nid]["tmin"]
        tmax = node_data[nid]["tmax"]

        xs = p0x + ts * vx
        ys = p0y + ts * vy

        in_mask = (ts >= tmin) & (ts <= tmax)
        if in_mask.any():
            ax.plot(xs[in_mask], ys[in_mask], c="tab:orange", lw=1.5, alpha=0.9)

        out_mask = ~in_mask
        if out_mask.any():
            ax.plot(xs[out_mask], ys[out_mask], c="tab:orange", lw=1.0, alpha=0.6, ls="--")

    target_scatter = ax.scatter([], [], c="tab:orange", label="Targets")
    agent_scatter = ax.scatter([], [], c="tab:blue", s=60, label="Agent")
    path_line, = ax.plot([], [], c="tab:blue", lw=1, alpha=0.6)

    ax.scatter([node_data["s"]["p0"][0]], [node_data["s"]["p0"][1]], c="tab:green", s=80, label="Depot")
    ax.legend(loc="upper right")

    trail_x = []
    trail_y = []

    def init():
        empty = np.empty((0, 2))
        target_scatter.set_offsets(empty)
        agent_scatter.set_offsets(empty)
        path_line.set_data([], [])
        return target_scatter, agent_scatter, path_line

    target_ids = [f"t{tar['id']}" for tar in targets]
    target_visit_times = [solution["times"][tid] for tid in target_ids]

    def update(frame_idx):
        t = frame_times[frame_idx]
        xs, ys = target_positions(t)
        target_scatter.set_offsets(list(zip(xs, ys)))

        colors = ["tab:purple" if t >= tv - 1e-6 else "tab:orange" for tv in target_visit_times]
        target_scatter.set_color(colors)

        ax_pos = agent_position(t)
        agent_scatter.set_offsets([ax_pos])

        trail_x.append(ax_pos[0])
        trail_y.append(ax_pos[1])
        path_line.set_data(trail_x, trail_y)
        return target_scatter, agent_scatter, path_line

    anim = FuncAnimation(fig, update, frames=frame_count, init_func=init, blit=True)
    anim.save(out_file, writer=PillowWriter(fps=25))
    plt.close(fig)


if __name__ == "__main__":
    targets, depot, T, v_max = make_toy_case()

    start = time.perf_counter()
    baseline = solve_baseline(targets, depot, T, v_max, verbose=True)
    baseline_time = time.perf_counter() - start

    start = time.perf_counter()
    gcs = solve_gcs(targets, depot, T, v_max, verbose=True)
    gcs_time = time.perf_counter() - start

    print("Baseline objective:", baseline["objective"])
    print("GCS objective:", gcs["objective"])
    print("Baseline runtime (s):", baseline_time)
    print("GCS runtime (s):", gcs_time)

    print("Baseline path:", _format_path(baseline["path"]))
    print("GCS path:", _format_path(gcs["path"]))

    create_animation(gcs, targets, T, out_file="visualization/mt_tsp_tour.gif")
    print("GIF saved to visualization/mt_tsp_tour.gif")
