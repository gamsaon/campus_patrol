#!/usr/bin/env bash
# Use the OS Python for ROS. Isolate neural network dependencies from colcon.
set -euo pipefail
cd "$(dirname "$0")"
if ! test -e /opt/ros/humble/setup.bash || ! /usr/bin/python3 -c 'import sys; assert sys.version_info[:2] == (3,10)'; then
    echo 'Ubuntu 22.04 + ROS 2 Humble + system Python 3.10 required' >&2
    exit 1
fi
backend=${1:-auto}
case $backend in
    auto)
        spec="$(nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader,nounits -i 0 2>/dev/null || true)"
        driver=${spec%%.*}
        cc=${spec##*, }
        cc=${cc/./}
        if [[ $driver =~ ^[0-9]+$ && $cc =~ ^[0-9]+$ ]] && ((driver >= 580 && cc >= 75)); then
            backend=cu130
        elif [[ $driver =~ ^[0-9]+$ && $cc =~ ^[0-9]+$ ]] && ((driver >= 525 && cc >= 60 && cc < 100)); then
            backend=cu126
        else
            echo 'No compatible GPU confirmed. For an explicit CPU-only inference trial: bash install.sh cpu' >&2
            exit 2
        fi ;;
    cu130|cu126|cpu) ;;
    *) echo 'Usage: bash install.sh [auto|cu130|cu126|cpu] [--skip-apt]' >&2; exit 2 ;;
esac
if [[ ${2:-} != --skip-apt ]]; then
    sudo apt-get update
    mapfile -t deps < packages.txt
    sudo apt-get install -y "${deps[@]}"
fi
VENV=${PATROL_VENV:-$HOME/.local/share/campus_patrol/vision}
echo "Vision runtime $backend in $VENV"
unset PYTHONPATH PYTHONHOME
/usr/bin/python3 -m venv "$VENV"
py=$VENV/bin/python
"$py" -m pip install --upgrade 'pip>=24,<27'
"$py" -m pip install --extra-index-url "https://download.pytorch.org/whl/$backend" \
    "torch==2.14.1+$backend" "torchvision==0.29.1+$backend" -r requirements.txt
"$py" -m pip check
if [[ $backend == cpu ]]; then device=cpu; else device=0; fi
"$py" -B scripts/check_vision.py "$device"
