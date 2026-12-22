#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec torchrun --standalone --nproc-per-node=8 "$root/train.py" B "$@"
