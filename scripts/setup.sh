#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task_conda="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$task_conda" ]]; then
  echo "Install Miniconda and put conda on PATH before running this script." >&2
  exit 1
fi
task_revision="822c2d8f877dd166c5b7d3c9f7e3c3b6589473b7"
task_vendor="vendor/mujoco_menagerie"
if [[ ! -d "$task_vendor/.git" ]]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$task_vendor"
  git -C "$task_vendor" sparse-checkout set franka_fr3 franka_emika_panda
  git -C "$task_vendor" fetch --depth 1 origin "$task_revision"
  git -C "$task_vendor" checkout --detach "$task_revision"
elif [[ "$(git -C "$task_vendor" rev-parse HEAD)" != "$task_revision" ]]; then
  echo "Existing Menagerie checkout differs from vendor-revisions.json; inspect it before changing revisions." >&2
  exit 1
else
  git -C "$task_vendor" sparse-checkout add franka_emika_panda  # Franka Hand model for the survey twin
fi
if "$task_conda" run -n fr-jenga python -c 'import sys' >/dev/null 2>&1; then
  "$task_conda" run -n fr-jenga python -m pip install -r requirements-lock.txt -e '.[dev,franka]'
else
  "$task_conda" env create -f environment.yml
fi
echo "Ready: conda activate fr-jenga"
