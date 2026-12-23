#!/bin/bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

SIM_IMAGE="${SIM_IMAGE:-px4_sitl_docker_sim:v1.16.0-alpha2}"
BRIDGE_IMAGE="${BRIDGE_IMAGE:-riai-gz-bridge}"
SIM_CONTAINER="${SIM_CONTAINER:-riai_sim}"
BRIDGE_CONTAINER="${BRIDGE_CONTAINER:-riai_gz_bridge}"

trap handle_exit EXIT
function handle_exit() {
    echo "Exiting simulation."
    docker rm -f "$SIM_CONTAINER" "$BRIDGE_CONTAINER" > /dev/null 2>&1 || true
    exit 0
}

echo "Setting up the simulation environment..."
num_vehicles=${1:-1}
ASSETS="$(cd ../gz_assets && pwd)"
export PX4_GZ_WORLD="riai_planner_paper_world"

GZ_ENV_ARGS=(-e GZ_IP=127.0.0.1)
[[ -n "${GZ_PARTITION:-}" ]] && GZ_ENV_ARGS+=(-e GZ_PARTITION)

HEADLESS_ARGS=()
DISPLAY_ARGS=()
if [[ "$2" == "--headless" ]]; then
    HEADLESS_ARGS=(--headless)
else
    xhost +local:docker > /dev/null
    DISPLAY_ARGS=(
        -e DISPLAY=$DISPLAY
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw
        -v "$HOME/.Xauthority:/home/dev/.Xauthority:ro"
    )
fi

camera_topics=""
for((vehicle=1; vehicle<=num_vehicles; vehicle++)); do
    camera_topic="/world/${PX4_GZ_WORLD}/model/x500_vision_${vehicle}/link/mono_cam/base_link/sensor/camera/image"
    camera_topics="$camera_topics $camera_topic"
done

docker rm -f "$SIM_CONTAINER" "$BRIDGE_CONTAINER" > /dev/null 2>&1 || true

echo "starting gz server and PX4..."
docker run -d --name "$SIM_CONTAINER" \
    --network host --ipc=host --gpus all \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e __NV_PRIME_RENDER_OFFLOAD=1 \
    -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
    "${GZ_ENV_ARGS[@]}" \
    "${DISPLAY_ARGS[@]}" \
    -v "$ASSETS/models:/workspace/px4_sitl_docker_sim/gz_assets/models:ro" \
    -v "$ASSETS/worlds:/workspace/px4_sitl_docker_sim/gz_assets/worlds:ro" \
    "$SIM_IMAGE" "${HEADLESS_ARGS[@]}" \
    --model x500_vision --autostart 4005 --vehicles "$num_vehicles" \
    --world "$PX4_GZ_WORLD" --origin 90,-81,3 --spacing 4 \
    -p EKF2_EV_CTRL=11 \
    -p EKF2_HGT_REF=3 \
    -p EKF2_GPS_CTRL=0 \
    -p EKF2_BARO_CTRL=0 \
    -p EKF2_RNG_CTRL=0 \
    -p NAV_DLL_ACT=0 > /dev/null

until docker logs "$SIM_CONTAINER" 2>&1 | grep -q "Simulation started."; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$SIM_CONTAINER" 2>/dev/null)" != "true" ]]; then
        echo "Simulator stopped."
        docker logs "$SIM_CONTAINER" 2>&1 | tail -20
        exit 1
    fi
    sleep 2
done

docker run -d --name "$BRIDGE_CONTAINER" \
    --network host --ipc=host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    "${GZ_ENV_ARGS[@]}" \
    "$BRIDGE_IMAGE" \
    bash -c "source /opt/ros/humble/setup.bash && exec ros2 run ros_gz_image image_bridge $camera_topics" > /dev/null
sleep 5

echo "Simulation started."
while true; do
    sleep 5
done
