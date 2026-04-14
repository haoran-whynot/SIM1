"""
Benchmark Lift2 cloth simulation speed with configurable timestep, assets, and physics parameters.
"""

import argparse
import ast
import csv
import os
import statistics
import sys
import time

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_NEWTON_ROOT = os.path.join(_PROJECT_ROOT, "newton")
if _NEWTON_ROOT not in sys.path:
    sys.path.insert(0, _NEWTON_ROOT)

import newton
import warp as wp

from components.randomization import Randomizer
from envs import LiftShortShirt
from tasks import Lift2ClothManip


class DummyViewer:
    """Minimal headless viewer shim for benchmark runs."""

    def __init__(self):
        self.vsync = False
        self.show_ui = False

    def begin_frame(self, time_value):
        pass

    def end_frame(self):
        pass

    def log_state(self, state):
        pass

    def log_gizmo(self, name, tf):
        pass

    def log_contacts(self, contacts, state):
        pass

    def set_model(self, model):
        pass

    def is_running(self):
        return True

    def is_paused(self):
        return False

    def is_key_down(self, key):
        return False

    def close(self):
        pass


class NullRecorder:
    """No-op recorder so benchmarking does not include I/O overhead."""

    def record_data(self, state, open_left_gripper, open_right_gripper):
        pass

    def save_data(self):
        pass

    def save_image(self, viewer, sim_frame):
        pass


def parse_scalar(value_text):
    lowered = value_text.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return ast.literal_eval(value_text)
    except (SyntaxError, ValueError):
        return value_text


def parse_overrides(entries):
    overrides = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Override must be KEY=VALUE, got: {entry}")
        key, raw_value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Override key is empty: {entry}")
        overrides[key] = parse_scalar(raw_value.strip())
    return overrides


def parse_cloth_pose(value):
    if value is None:
        return None
    parts = [float(x.strip()) for x in value.split(",") if x.strip()]
    if len(parts) != 6:
        raise ValueError("--cloth-pose expects 6 comma-separated values: x,y,z,rx,ry,rz")
    return np.asarray(parts, dtype=np.float64)


def resolve_path(path):
    if path is None:
        return None
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(_PROJECT_ROOT, path))


def percentile(sorted_values, q):
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = pos - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def summarize_latencies(name, latencies_s, frame_dt, sim_dt, sim_substeps):
    lat_sorted = sorted(latencies_s)
    mean_s = statistics.fmean(latencies_s)
    stdev_s = statistics.stdev(latencies_s) if len(latencies_s) > 1 else 0.0
    return {
        "name": name,
        "samples": len(latencies_s),
        "mean_ms": mean_s * 1000.0,
        "std_ms": stdev_s * 1000.0,
        "min_ms": lat_sorted[0] * 1000.0,
        "p50_ms": percentile(lat_sorted, 0.50) * 1000.0,
        "p95_ms": percentile(lat_sorted, 0.95) * 1000.0,
        "max_ms": lat_sorted[-1] * 1000.0,
        "hz": 1.0 / mean_s if mean_s > 0.0 else 0.0,
        "sim_seconds_per_second": frame_dt / mean_s if mean_s > 0.0 else 0.0,
        "substeps_per_second": sim_substeps / mean_s if mean_s > 0.0 else 0.0,
        "ms_per_substep": (mean_s * 1000.0) / sim_substeps if sim_substeps > 0 else 0.0,
        "sim_dt": sim_dt,
        "frame_dt": frame_dt,
        "sim_substeps": sim_substeps,
    }


def run_benchmark(name, fn, warmup_steps, benchmark_steps, frame_dt, sim_dt, sim_substeps):
    for _ in range(warmup_steps):
        fn()
    wp.synchronize()

    latencies_s = []
    for _ in range(benchmark_steps):
        wp.synchronize()
        start_t = time.perf_counter()
        fn()
        wp.synchronize()
        latencies_s.append(time.perf_counter() - start_t)

    return summarize_latencies(name, latencies_s, frame_dt, sim_dt, sim_substeps)


def print_summary(summary):
    print(
        f"[{summary['name']}] "
        f"mean={summary['mean_ms']:.3f} ms, "
        f"p50={summary['p50_ms']:.3f} ms, "
        f"p95={summary['p95_ms']:.3f} ms, "
        f"hz={summary['hz']:.2f}, "
        f"sim_speed={summary['sim_seconds_per_second']:.2f}x"
    )


def build_task(args, frame_dt, sim_dt):
    np.random.seed(args.seed)

    randomizer = Randomizer(
        pos_range=[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        rot_range=[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        axis=[-1, 1, 1],
    )

    physics_overrides = parse_overrides(args.physics_override)
    env_overrides = parse_overrides(args.env_override)
    cloth_pose = parse_cloth_pose(args.cloth_pose)

    env = LiftShortShirt(
        randomizer=randomizer,
        physics_json=resolve_path(args.physics_json),
        cloth_pos_rot=cloth_pose,
        physics_params=physics_overrides or None,
        robot_urdf_path=resolve_path(args.robot_urdf),
        cloth_usd_path=resolve_path(args.cloth_usd),
        cloth_mesh_prim_path=args.cloth_prim_path,
        env_overrides=env_overrides or None,
        cloth_solver_backend=args.cloth_solver_backend,
        style3d_panel_axes=args.style3d_panel_axes,
    )

    viewer = DummyViewer()
    recorder = NullRecorder()

    task = Lift2ClothManip(
        viewer=viewer,
        env=env,
        recorder=recorder,
        fps=1.0 / frame_dt,
        sim_substeps=args.sim_substeps,
        mode="benchmark",
        save_image=False,
        ik_iters=args.ik_iterations,
        cloth_solver_iterations=args.cloth_iterations,
        capture_graph=args.cuda_graph,
        use_mujoco_cpu=args.use_mujoco_cpu,
        cloth_solver_kwargs=parse_overrides(args.cloth_solver_override),
        rigid_solver_kwargs=parse_overrides(args.rigid_solver_override),
        cloth_solver_backend=args.cloth_solver_backend,
        cloth_solver_variant=args.cloth_solver_variant,
    )
    task.prepare_benchmark(
        left_open=args.left_gripper_open,
        right_open=args.right_gripper_open,
        rebuild_bvh=True,
    )
    return task


def collect_metadata(task, args, frame_dt, sim_dt):
    tri_count = int(getattr(task.env, "cloth_triangles", np.zeros((0, 3))).shape[0])
    return {
        "robot_urdf_path": task.env.robot_urdf_path,
        "cloth_usd_path": task.env.cloth_usd_path,
        "cloth_mesh_prim_path": task.env.cloth_mesh_prim_path,
        "particle_count": int(task.model.particle_count),
        "triangle_count": tri_count,
        "edge_count": int(task.model.edge_count),
        "shape_count": int(task.model.shape_count),
        "body_count": int(task.model.body_count),
        "joint_coord_count": int(task.model.joint_coord_count),
        "fps": 1.0 / frame_dt,
        "frame_dt": frame_dt,
        "sim_dt": sim_dt,
        "sim_substeps": int(args.sim_substeps),
        "ik_iterations": int(task.ik_iters),
        "cloth_iterations": int(task.cloth_solver_iterations),
        "cloth_solver_backend": str(task.cloth_solver_backend),
        "cloth_solver_variant": str(getattr(task, "cloth_solver_variant", "avbd")),
        "cuda_graph": bool(getattr(task, "capture_graph_enabled", args.cuda_graph)),
        "use_mujoco_cpu": bool(args.use_mujoco_cpu),
    }


def maybe_write_csv(csv_path, metadata, summaries):
    if not csv_path:
        return

    output_path = resolve_path(csv_path)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    rows = []
    for summary in summaries:
        row = dict(metadata)
        row.update(summary)
        rows.append(row)

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] CSV saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Lift2 cloth physics speed")
    parser.add_argument("--warmup-steps", type=int, default=30, help="Warmup iterations before timing")
    parser.add_argument("--benchmark-steps", type=int, default=200, help="Timed benchmark iterations")
    parser.add_argument(
        "--measure",
        choices=["all", "bvh", "physics", "physics_with_bvh", "step"],
        default="all",
        help="What to benchmark",
    )
    parser.add_argument("--fps", type=float, default=60.0, help="Render/control FPS used to derive frame_dt")
    parser.add_argument("--sim-substeps", type=int, default=24, help="Physics substeps per frame")
    parser.add_argument(
        "--sim-dt",
        type=float,
        default=None,
        help="Override physics timestep directly. When set, fps is derived as 1 / (sim_dt * sim_substeps).",
    )
    parser.add_argument("--robot-urdf", type=str, default=None, help="Override robot URDF path")
    parser.add_argument("--cloth-usd", type=str, default=None, help="Override cloth USD/USDC path")
    parser.add_argument("--cloth-prim-path", type=str, default="/root/Mesh", help="Mesh prim path inside cloth USD")
    parser.add_argument("--cloth-pose", type=str, default=None, help="x,y,z,rx,ry,rz in radians")
    parser.add_argument("--physics-json", type=str, default=None, help="Physics JSON config path")
    parser.add_argument(
        "--physics-override",
        action="append",
        default=[],
        help="Override env physics parameter, e.g. --physics-override tri_ke=200.0",
    )
    parser.add_argument(
        "--env-override",
        action="append",
        default=[],
        help="Override env attribute, e.g. --env-override CLOTH_SCALE=0.001",
    )
    parser.add_argument("--ik-iterations", type=int, default=24, help="IK iterations per frame")
    parser.add_argument("--cloth-iterations", type=int, default=12, help="Cloth solver iterations per substep")
    parser.add_argument(
        "--cloth-solver-backend",
        choices=["vbd", "style3d"],
        default="vbd",
        help="Select cloth solver backend",
    )
    parser.add_argument(
        "--cloth-solver-variant",
        choices=["avbd", "classic"],
        default="avbd",
        help="Select VBD implementation when --cloth-solver-backend=vbd",
    )
    parser.add_argument(
        "--style3d-panel-axes",
        choices=["xy", "xz", "yz"],
        default="xy",
        help="2D panel projection used when cloth solver backend is style3d",
    )
    parser.add_argument(
        "--cloth-solver-override",
        action="append",
        default=[],
        help="Override SolverVBD kwargs, e.g. --cloth-solver-override use_tile_solve=False",
    )
    parser.add_argument(
        "--rigid-solver-override",
        action="append",
        default=[],
        help="Override SolverMuJoCo kwargs, e.g. --rigid-solver-override njmax=300000",
    )
    parser.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Warp CUDA graph capture when available",
    )
    parser.add_argument(
        "--use-mujoco-cpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force rigid solver to use MuJoCo CPU path",
    )
    parser.add_argument("--left-gripper-open", type=float, default=1.0, help="Static left gripper openness")
    parser.add_argument("--right-gripper-open", type=float, default=1.0, help="Static right gripper openness")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--csv-out", type=str, default=None, help="Optional CSV output path")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.sim_substeps <= 0:
        raise ValueError("--sim-substeps must be > 0")
    if args.warmup_steps < 0 or args.benchmark_steps <= 0:
        raise ValueError("--warmup-steps must be >= 0 and --benchmark-steps must be > 0")

    if args.sim_dt is not None:
        sim_dt = float(args.sim_dt)
        frame_dt = sim_dt * args.sim_substeps
    else:
        frame_dt = 1.0 / float(args.fps)
        sim_dt = frame_dt / args.sim_substeps

    if sim_dt <= 0.0:
        raise ValueError("--sim-dt must be > 0")

    task = build_task(args, frame_dt=frame_dt, sim_dt=sim_dt)
    metadata = collect_metadata(task, args, frame_dt=frame_dt, sim_dt=sim_dt)

    print("=== Benchmark Configuration ===")
    for key, value in metadata.items():
        print(f"{key}: {value}")

    summaries = []
    benchmarks = []

    if args.measure in {"all", "bvh"}:
        benchmarks.append(("bvh_rebuild", lambda: task.cloth_solver.rebuild_bvh(task.state_0)))
    if args.measure in {"all", "physics"}:
        benchmarks.append(("physics_only", task.launch_physics))
    if args.measure in {"all", "physics_with_bvh"}:
        benchmarks.append(("physics_with_bvh", lambda: (task.cloth_solver.rebuild_bvh(task.state_0), task.launch_physics())))
    if args.measure in {"all", "step"}:
        benchmarks.append(("full_step", task.step))

    try:
        for name, fn in benchmarks:
            task.reset()
            task.prepare_benchmark(
                left_open=args.left_gripper_open,
                right_open=args.right_gripper_open,
                rebuild_bvh=True,
            )
            summary = run_benchmark(
                name=name,
                fn=fn,
                warmup_steps=args.warmup_steps,
                benchmark_steps=args.benchmark_steps,
                frame_dt=frame_dt,
                sim_dt=sim_dt,
                sim_substeps=args.sim_substeps,
            )
            summaries.append(summary)
            print_summary(summary)
    finally:
        task.viewer.close()

    maybe_write_csv(args.csv_out, metadata, summaries)


if __name__ == "__main__":
    main()
