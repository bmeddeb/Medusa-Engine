#!/bin/sh
# Run from the repository root on the Mac Studio.
set -eu
case "${1:-}" in
    --download) fetch=--download; tools=--fetch-tools ;;
    "") fetch=""; tools="" ;;
    *) echo 'Usage: sh scripts/studio.sh [--download]' >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
python3 -c 'import sys; sys.path.insert(0, "scripts"); import models; models.require_studio()'
python3 scripts/models.py control $fetch
sh scripts/native.sh
python3 scripts/reference.py control $tools
python3 scripts/models.py qwen4 $fetch
python3 scripts/reference.py qwen4
