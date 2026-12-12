#!/usr/bin/env bash
# DEVA baseline, online and semi-online, on the per-frame predictions written by run_heldout.sh and run_plug.sh.
#   GPU=0 HEADS="proxy maskclip sclip naclip" bash scripts/run_deva.sh kitti_step val
# All runs use mixed precision. CamVid uses DEVA's default size of 480 px. KITTI-STEP uses its native height of 375 px,
# because online DEVA at 480 px in fp32 runs out of memory on a 24 GB GPU. MaskCLIP gives so many segments on KITTI-STEP that
# online DEVA also needs a limit on the number of objects in memory.
set -e
cd "$(dirname "$0")/.."
DS=$1; S=$2; T=${DS}_${S}
DEVA_ROOT=${DEVA_ROOT:-third_party/DEVA}
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=.:$DEVA_ROOT PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
for HEAD in ${HEADS:-proxy maskclip sclip naclip}; do
  SUF=$([ "$HEAD" = proxy ] || echo "_$HEAD")
  for MODE in online semionline; do
    ARGS=(--chunk_size 4 --amp)
    if [ "$DS" = kitti_step ]; then
      ARGS+=(--size 375)
      if [ "$HEAD" = maskclip ] && [ "$MODE" = online ]; then ARGS+=(--max_num_objects 200); fi
    fi
    $PY pipeline/deva.py --dataset $DS --split $S --src results/${T}__trk2${SUF}__perframe \
        --name ${T}__deva${SUF}__$MODE --mode $MODE --model $DEVA_ROOT/saves/DEVA-propagation.pth "${ARGS[@]}"
  done
  $PY tools/eval_tc.py results/${T}__deva${SUF}__online results/${T}__deva${SUF}__semionline
done
