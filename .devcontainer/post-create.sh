#!/usr/bin/env bash

# Fail fast, fail early, fail loud.
set -euo pipefail

echo "==> Upgrading OS packages"
sudo apt-get update
sudo apt-get upgrade --yes

echo "==> Installing required packages and useful development tools"
sudo apt-get install --yes file python3-full ripgrep starship

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "==> Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh
fi
