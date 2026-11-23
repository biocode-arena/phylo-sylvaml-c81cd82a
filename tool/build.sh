#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/bin"
g++ -std=c++20 -O3 -march=native -funroll-loops -fno-trapping-math -fno-math-errno -fopenmp \
    -Wall -Wextra -Wno-unused-parameter \
    "$DIR/src/main.cpp" -o "$DIR/bin/sylvaml"
