#!/usr/bin/env python3
"""
Optimality-gap experiment of the iterative assignment and planning method
(plan_type 1), run offline: only the planning phase (F3) is executed, without
the simulator, so each run stops as soon as the needed information exists.

Inputs of each run (scenario) are taken from previous simulated missions:
  - start positions of the UAVs at the beginning of F3 (assignation_results.csv),
  - detected tasks (perception_results.csv), placed at the mission height,
  - static obstacles, read from the Gazebo world.
Planner parameters are the ones of riai.launch.py / launch_batch.sh.

For every run the planner stores (MultiRRTStarPlanner.last_gap_info):
  - lb_cost, lb_length: optimal assignment of the first iteration (no
    interaction between UAVs), approximate lower bound of the optimum,
  - lb_euclid_length: strict lower bound with straight-line distances,
  - final_cost, final_length: solution of the method.

Usage (from the scripts folder, with ROS 2 sourced):
    python3 gap_experiment.py                      # 1..7 UAVs, 40 runs each
    python3 gap_experiment.py --sizes 4 7 --runs-per-size 10 --workers 8
The output CSV is appended, so an interrupted experiment can be resumed.
"""

import argparse
import csv
import multiprocessing as mp
import os
import queue
import random
import re
import sys
import time
import zlib
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)

# Parameters of riai.launch.py and launch_batch.sh (MISSION_RADIUS[1], MISSION_HEIGHT[1]).
PARAMS = {
    "mission_frame": [108.28299713134766, -94.181564331054688, 15.0],
    "mission_radius": 15.0,
    "mission_height": 15.0,
    "step_size": 1.0,
    "n_steps": 2000,
    "space_coef": 0.8,
    "time_coef": 0.2,
    "avg_speed": 1.0,
    "spatial_tol": 1.5,
    "time_tol": 100.0,
    "cylinder_height": 2.0,
    "cylinder_radius": 0.5,
}

FIELDS = [
    "n_vehicles", "n_tasks", "starts_reconstructed", "mission_id", "rep", "seed", "status", "planning_time",
    "n_pairs_first", "n_pairs_final",
    "lb_cost", "final_cost", "gap_cost",
    "lb_length", "final_length", "gap_length",
    "lb_euclid_length", "gap_euclid_length",
]


def load_obstacles(world_file):
    """Positions (x, y, z) of the models named obstacle_* in the Gazebo world."""
    with open(world_file) as f:
        world = f.read()
    obstacles = []
    for block in re.findall(r"<include>(.*?)</include>", world, re.S):
        name = re.search(r"<name>(.*?)</name>", block)
        pose = re.search(r"<pose[^>]*>(.*?)</pose>", block)
        if name and pose and name.group(1).startswith("obstacle"):
            x, y, z = [float(v) for v in pose.group(1).split()[:3]]
            obstacles.append((x, y, z))
    return obstacles


def load_scenarios(results_dir):
    """Scenarios {n_vehicles: [scenario]} with the complete planner inputs."""
    with open(os.path.join(results_dir, "mission_results.csv"), newline="") as f:
        missions = list(csv.DictReader(f))

    vehicles = defaultdict(dict)
    with open(os.path.join(results_dir, "assignation_results.csv"), newline="") as f:
        for row in csv.DictReader(f):
            vehicles[row["mission_id"]][int(row["vehicle_id"])] = (
                float(row["x"]), float(row["y"]), float(row["z"]))

    tasks = defaultdict(dict)
    with open(os.path.join(results_dir, "perception_results.csv"), newline="") as f:
        for row in csv.DictReader(f):
            tasks[row["mission_id"]][int(row["task_id"])] = (float(row["x"]), float(row["y"]))

    scenarios = defaultdict(list)
    skipped = 0
    for mission in missions:
        mission_id = mission["mission_id"]
        n_vehicles = int(mission["n_vehicles"])
        if not tasks[mission_id] or not vehicles[mission_id]:
            skipped += 1
            continue
        starts = list(vehicles[mission_id].values())
        # The start position is only logged for the UAVs that received a task.
        # The missing ones are the free points of the perception circle.
        missing = loiter_start_points(n_vehicles)
        for start in starts:
            missing.pop(min(range(len(missing)), key=lambda k: dist(missing[k], start)))
        scenarios[n_vehicles].append({
            "mission_id": mission_id,
            "starts": starts + missing,
            "starts_reconstructed": len(missing),
            "tasks": [tasks[mission_id][t] for t in sorted(tasks[mission_id])],
        })
    return scenarios, skipped


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** .5


def loiter_start_points(n_vehicles):
    """Positions of the UAVs at the end of F2: start points of the loiter
    formation of Planner (radius mission_radius - 2, angles 2*pi*k/n). The
    logged start positions are within ~0.6 m of these points."""
    import math
    cx, cy, _ = PARAMS["mission_frame"]
    radius = PARAMS["mission_radius"] - 2.0
    return [(cx + radius * math.cos(2 * math.pi * k / n_vehicles),
             cy + radius * math.sin(2 * math.pi * k / n_vehicles),
             PARAMS["mission_height"]) for k in range(n_vehicles)]


def run_planning(scenario, obstacles, seed, out_queue):
    """Child process: runs the planning phase (F3) of the proposed method."""
    sys.stdout = open(os.devnull, "w")  # the planner prints every candidate
    sys.path.insert(0, os.path.join(REPO_DIR, "src", "planning"))

    import numpy as np
    from geometry_msgs.msg import Pose
    from planning.planner import Planner
    from planning.utils import model_static_obstacles

    random.seed(seed)
    np.random.seed(seed)

    frame = Pose()
    frame.position.x, frame.position.y, frame.position.z = PARAMS["mission_frame"]
    planner = Planner(
        frame,
        PARAMS["mission_radius"],
        PARAMS["mission_height"],
        len(scenario["starts"]),
        PARAMS["step_size"],
        PARAMS["n_steps"],
        PARAMS["space_coef"],
        PARAMS["time_coef"],
        PARAMS["avg_speed"],
        PARAMS["spatial_tol"],
        PARAMS["time_tol"],
        PARAMS["cylinder_height"],
        PARAMS["cylinder_radius"],
    )

    # Same inputs as Planner.get_tasks_planning.
    start_poses = [(f"{n}", np.array([x, y, z, .0]))
                   for n, (x, y, z) in enumerate(scenario["starts"])]
    goal_poses = [(f"{n}", np.array([x, y, PARAMS["mission_height"], planner._t_final]))
                  for n, (x, y) in enumerate(scenario["tasks"])]
    obstacle_poses = []
    for x, y, z in obstacles:
        p = Pose()
        p.position.x, p.position.y, p.position.z = x, y, z
        obstacle_poses.append(p)
    static_obstacles = model_static_obstacles(
        obstacle_poses, planner._t_final, PARAMS["cylinder_height"], PARAMS["cylinder_radius"])

    t0 = time.perf_counter()
    planner.multi_rrt_star_plan(start_poses, goal_poses, static_obstacles)
    elapsed = time.perf_counter() - t0
    out_queue.put((elapsed, planner.rtt_planner.last_gap_info))


def gap(value, bound):
    return (value - bound) / bound if bound > 0 else float("nan")


def build_row(job, status, elapsed=None, info=None):
    row = {
        "n_vehicles": job["n_vehicles"],
        "n_tasks": len(job["scenario"]["tasks"]),
        "starts_reconstructed": job["scenario"]["starts_reconstructed"],
        "mission_id": job["scenario"]["mission_id"],
        "rep": job["rep"],
        "seed": job["seed"],
        "status": status,
        "planning_time": "" if elapsed is None else f"{elapsed:.3f}",
    }
    if info:
        row.update({k: info[k] for k in (
            "n_pairs_first", "n_pairs_final", "lb_cost", "final_cost",
            "lb_length", "final_length", "lb_euclid_length")})
        row["gap_cost"] = gap(info["final_cost"], info["lb_cost"])
        row["gap_length"] = gap(info["final_length"], info["lb_length"])
        row["gap_euclid_length"] = gap(info["final_length"], info["lb_euclid_length"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=os.path.join(SCRIPT_DIR, "results"),
                        help="Folder with the CSVs of the simulated missions (inputs).")
    parser.add_argument("--world", default=os.path.join(REPO_DIR, "gz_assets", "worlds", "riai_planner_paper_world.sdf"))
    parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "results", "gap_results.csv"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--runs-per-size", type=int, default=40)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--timeout", type=float, default=900.0, help="Seconds per run before it is killed.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Only list the runs.")
    args = parser.parse_args()

    obstacles = load_obstacles(args.world)
    scenarios, skipped = load_scenarios(args.results_dir)
    print(f"Obstacles: {len(obstacles)}. Scenarios skipped (no tasks or no UAV logged): {skipped}.")

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            done = {(r["mission_id"], r["rep"]) for r in csv.DictReader(f) if r["status"] == "ok"}

    jobs = []
    for n in args.sizes:
        available = scenarios.get(n, [])
        print(f"{n} UAVs: {len(available)} scenarios, {args.runs_per_size} runs.")
        if not available:
            continue
        for i in range(args.runs_per_size):
            scenario = available[i % len(available)]
            rep = i // len(available)
            if (scenario["mission_id"], str(rep)) in done:
                continue
            jobs.append({
                "n_vehicles": n, "scenario": scenario, "rep": rep,
                "seed": (args.seed + zlib.crc32(f"{scenario['mission_id']}-{rep}".encode())) % (2 ** 31),
            })
    print(f"Pending runs: {len(jobs)} (already done: {len(done)}).")
    if args.dry_run or not jobs:
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new_file = not os.path.exists(args.out)
    out = open(args.out, "a", newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    ctx = mp.get_context("fork")
    running = []  # (process, queue, job, deadline)
    pending = list(jobs)
    finished = 0
    try:
        while pending or running:
            while pending and len(running) < args.workers:
                job = pending.pop(0)
                q = ctx.Queue()
                p = ctx.Process(target=run_planning, args=(job["scenario"], obstacles, job["seed"], q))
                p.start()
                running.append((p, q, job, time.time() + args.timeout))

            still_running = []
            for p, q, job, deadline in running:
                try:
                    elapsed, info = q.get_nowait()
                    row = build_row(job, "ok" if info else "no_info", elapsed, info)
                    p.join()
                except queue.Empty:
                    if p.is_alive() and time.time() < deadline:
                        still_running.append((p, q, job, deadline))
                        continue
                    status = "timeout" if p.is_alive() else f"error_{p.exitcode}"
                    p.kill()
                    p.join()
                    row = build_row(job, status)
                writer.writerow(row)
                out.flush()
                finished += 1
                print(f"[{finished}/{len(jobs)}] {job['n_vehicles']} UAVs, mission {job['scenario']['mission_id']}"
                      f" rep {job['rep']}: {row['status']}"
                      + (f", gap {100 * row['gap_cost']:.1f} %" if row["status"] == "ok" else ""))
            running = still_running
            time.sleep(0.2)
    finally:
        for p, _, _, _ in running:
            p.kill()
        out.close()


if __name__ == "__main__":
    main()
