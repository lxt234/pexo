#!/usr/bin/env bash
# One-command setup script for running pexo on Android via Termux.
# Supports Qualcomm Adreno, ARM Mali, and Samsung Xclipse GPUs via Vulkan/OpenCL.
set -euo pipefail

echo "[pexo] Updating Termux packages..."
pkg update -y
pkg install -y python git vulkan-tools || pkg install -y python git

echo "[pexo] Installing pexo (editable, zero required Python dependencies)..."
python3 -m pip install --no-build-isolation -e .

echo "[pexo] Probing Android hardware..."
python3 -m pexo devices

cat <<'EOF'

[pexo] Ready! Start an Android cluster node with:

  # Auto-discover Linux/Android peers on the same Wi-Fi:
  python3 -m pexo run --port 52415

  # Or join a specific Linux node directly (useful on mobile hotspots):
  python3 -m pexo run --port 52415 --peers 192.168.1.10:52415

EOF
