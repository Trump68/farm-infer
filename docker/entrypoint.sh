#!/usr/bin/env bash
set -euo pipefail

cd /workspace

pip install -q --no-cache-dir --no-deps -e .

case "${1:-serve}" in
  serve|stylograph-serve)
    shift || true
    exec stylograph-serve "$@"
    ;;
  predict)
    shift
    exec stylograph-predict "$@"
    ;;
  fetch-weights)
    shift
    exec stylograph-fetch-weights "$@"
    ;;
  test)
    shift
    exec python -m pytest "$@"
    ;;
  bash|shell)
    shift || true
    exec bash "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
