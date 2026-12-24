#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source iteration/env.sh
exec 9>iteration/cache.lock
flock -n 9 || exit 1
.train-env/bin/python iteration/cache_views.py "${1:-cpu}" 2>&1 | tee -a iteration/cache.log
