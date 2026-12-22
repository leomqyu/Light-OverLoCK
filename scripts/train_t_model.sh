#!/usr/bin/env bash
set -eu
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec torchrun --standalone --nproc-per-node=3 "$root/train.py" T "$@"
