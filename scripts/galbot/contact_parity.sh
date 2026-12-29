#!/bin/bash
set -eo pipefail
export GALBOT_TRAIN_ROOT="$(pwd -P)"
export GALBOT_CONTACT_PARITY="$GALBOT_TRAIN_ROOT/out/recheck/contact-parity/$1"
test "$(sha256sum "$GALBOT_CONTACT_PARITY/check.py"|cut -d' ' -f1)" = "$2"
export XDG_RUNTIME_DIR=$(mktemp -d /tmp/galbot-contact-XXXXXX)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
tk="$GALBOT_TRAIN_ROOT/.cache/tk-local/usr/lib"
export LD_LIBRARY_PATH="$tk/x86_64-linux-gnu:$tk${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$tk/python3.12:$tk/python3.12/lib-dynload${PYTHONPATH:+:$PYTHONPATH}"
source ecm2027_sim_track/scripts/runtime_common.sh
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 HEADLESS=1 TMPDIR="$GALBOT_TRAIN_ROOT/.cache/tmp" XDG_CACHE_HOME="$GALBOT_TRAIN_ROOT/.cache/xdg"
unset DISPLAY XAUTHORITY
KIT="--no-window --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16"
exec "$PYTHON_BIN" -Bu "$GALBOT_CONTACT_PARITY/check.py" --enable_cameras --kit_args="$KIT"
