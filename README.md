# Multi-UAV Architecture for Collaborative Perception and Task-Oriented Planning

The use of multiple unmanned aerial vehicles (UAVs) increasingly demands advanced autonomous capabilities to perceive the environment, coordinate multiple platforms, and execute tasks safely and efficiently in complex and dynamic environments. In this context, this work presents a multi-UAV architecture oriented toward task-based missions that integrates cooperative perception, planning, and navigation within a unified perception-decision-action cycle. The system enables robust detection and georeferencing of fiducial markers through the fusion of distributed observations and transforms this information into a joint task-assignment and collision-free trajectory planning problem. This problem is solved iteratively using candidate trajectories generated with RRT* and the Kuhn–Munkres algorithm. A navigation module specifically designed for multi-UAV systems enables coordinated execution and supervision. The proposed method is validated through extensive simulations with fleets composed of different numbers of aerial robots, showing significant improvements in efficiency and total mission time compared to decoupled approaches, with computation times of a few seconds.

## Simulation

Requirements: Docker and an NVIDIA GPU with the NVIDIA Container Toolkit.

```bash
git clone --recursive https://github.com/mdominmo/RIAI-planner-paper.git
cd RIAI-planner-paper
unzip gz_assets.zip

./px4-sitl-docker-sim/scripts/build_docker.sh -v v1.16.0-alpha2
docker build -t riai-planner-paper .
docker build -f docker/Dockerfile.gz_bridge -t riai-gz-bridge docker
```

Run all experiments (7 fleet sizes × 3 methods × 40 runs; results in `scripts/results/`):

```bash
./scripts/launch_batch.sh
```

Run a subset (methods: 1 proposed, 2 M1, 3 M2):

```bash
VEHICLES="2 4" PLANS="1" RUNS=1 ./scripts/launch_batch.sh
```

Start only the simulator with N UAVs:

```bash
./scripts/launch_simulator.sh N
```

## Video

A demonstration video of a complete mission in the simulation environment (phases F2 Perception, F3 Planning and F4 Execution) is available on YouTube: https://www.youtube.com/watch?v=1GMYdJUxxpo
