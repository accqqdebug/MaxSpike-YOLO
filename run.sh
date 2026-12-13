#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:-train}
shift || true
export GEN1_ARCHIVES=$(realpath "${GEN1_ARCHIVES:?Set GEN1_ARCHIVES to the directory containing the GEN1 ZIP files}")
out=$(realpath -m "${RUN_DIR:-$root/run}")
mkdir -p "$out"
export GEN1_HEAD_PROFILE="$root/settings.json"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd "$out"
p=${PYTHON:-python}
common=(-backbone mdsresnet-34 -fusion -decode spiking -precision 16-mixed -T 5 -tbin 2 -num_workers 4)
case "$mode" in
 train) exec "$p" -u "$root/src/object_detection.py" "${common[@]}" -augmentation -b 4 -epochs 100 -early_stopping -save_ckpt -path "$out/data/processed_spikssd" "$@" ;;
 val|test)
   ck=${CHECKPOINT:-$(cat "$out/best_for_test.txt")}
   ck=$(realpath "$ck")
   data="$out/data/gen1_complete_1129"
   if [ "$mode" = val ]; then data="${data}_val_as_test"; fi
   mkdir -p "$out/eval_$mode"; cd "$out/eval_$mode"
   exec "$p" -u "$root/src/object_detection.py" "${common[@]}" -no_train -test -pretrained "$ck" -b 1 -path "$data" "$@" ;;
 *) echo "Usage: bash run.sh train|val|test" >&2; exit 2 ;;
esac
