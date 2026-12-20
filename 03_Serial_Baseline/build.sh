#!/usr/bin/env bash
# Linux / macOS / WSL / Colab:  bash build.sh
set -e
g++ -O2 -std=c++17 -ffp-contract=off -Wall -Wextra serial.cpp -o serial
g++ -O2 -std=c++17 scripts/membw.cpp -o membw
echo "built: ./serial  ./membw"
