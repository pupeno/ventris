#!/usr/bin/env bash

# Fail fast, fail early, fail loud.
set -euo pipefail

echo "==> Upgrading OS packages"
sudo apt-get update
sudo apt-get upgrade --yes

echo "==> Installing required packages and useful development tools"
sudo apt-get install --yes file python3-full ripgrep starship
