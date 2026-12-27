#!/usr/bin/env bash
# Entry point for every run in the paper. See README.md.
#
#   ./run.sh setup                                     clone the four pipelines, patch them, install, fetch the data
#   ./run.sh eva | mai | adapter_plus | vpt | scratch  run one pipeline: tuning, selection, refits
#
# Options:  --data DIR   preprocessed VTAB-1K release           (default: data/vtab-1k)
#           --task NAME  one task, e.g. dtd                     (default: all 19)
#           --arm NAME   original | revised | peft              (default: all three; not used by scratch)
#                        vpt also has corrected | head_lr | lower_lr | both; --arm revised runs all four (16 configs)
#
# Jobs are spread over all visible GPUs, one job per GPU at a time (JOBS_PER_GPU=3 ./run.sh vpt: three). Everything
# printed here is also appended to runs/run.log; each job writes its own log under runs/logs/. Finished work is skipped,
# so a stopped command can be started again. Every command ends by printing the results so far.
set -euo pipefail
CALLER=$PWD
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

TASKS="caltech101 cifar clevr_count clevr_dist diabetic_retinopathy dmlab dsprites_loc dsprites_ori dtd eurosat kitti
       oxford_flowers102 oxford_iiit_pet patch_camelyon resisc45 smallnorb_azi smallnorb_ele sun397 svhn"

# Pinned upstream code
EVA_URL=https://github.com/BenediktAlkin/vtab1k-pytorch   EVA_COMMIT=007fd7b418bdeed98634f98363b7584487ca064c
MAI_URL=https://github.com/OSU-MLB/ViT_PEFT_Vision        MAI_COMMIT=cea7e21b2ddecef8172f5d177da5a29d531c4279
AP_URL=https://github.com/visinf/adapter_plus             AP_COMMIT=191c4ab26fc97ea09ae390383ff79327822853ff
VPT_URL=https://github.com/KMnP/vpt                       VPT_COMMIT=4410440ec1b489f24f66b9fad3d9b10ff3443567

# Grids outside the config files (Adapter+ and VPT take them on the command line)
AP_LRS="1e-5 3e-5 1e-4"
AP_HEAD_LR=1e-3
AP_RANKS="1 2 4 8 16 32"
VPT_LRS="6e-6 2e-5 6e-5 2e-4"   # base rates: their code multiplies by batch size / 256 = 1/2, so 3e-6 1e-5 3e-5 1e-4
VPT_HEAD_LR=1e-3                # used as is

cmd=${1:-help}
shift || true
if [ "${cmd#_}" != "$cmd" ]; then   # internal: one job of a pipeline, started by the commands below
  arm=$1 task=$2
else
  DATA=$ROOT/data/vtab-1k TASK=all ARM=all
  while [ $# -gt 0 ]; do
    case $1 in
      --data) case $2 in /*) DATA=$2 ;; *) DATA=$CALLER/$2 ;; esac ;;
      --task) TASK=$2 ;;
      --arm) ARM=$2 ;;
      *) echo "unknown option $1"; exit 1 ;;
    esac
    shift 2
  done
  [ "$TASK" = all ] && TASK=$TASKS
  [ "$ARM$cmd" = allvpt ] && ARM="original corrected head_lr lower_lr both peft"
  [ "$ARM$cmd" = revisedvpt ] && ARM="corrected head_lr lower_lr both"
  [ "$ARM" = all ] && ARM="original revised peft"
  export DATA
  LOGS=$ROOT/runs/logs
  mkdir -p "$LOGS"
  exec > >(tee -a "$ROOT/runs/run.log") 2>&1
  echo "$(date '+%F %T') ./run.sh $cmd: tasks [$(echo $TASK)] arms [$ARM] data $DATA"
fi

pool() {   # stdin: lines "name<TAB>command". Runs them on all GPUs, JOBS_PER_GPU at a time per GPU, each with its own log.
  local jobs gpus n g pids=()
  jobs=$(cat)
  gpus=$(nvidia-smi -L | wc -l)
  n=$((gpus * ${JOBS_PER_GPU:-1}))
  for g in $(seq 0 $((n - 1))); do
    echo "$jobs" | awk -v n="$n" -v g="$g" '(NR - 1) % n == g' | while IFS=$'\t' read -r name job; do
      [ -n "$name" ] || continue
      echo "$(date +%T) start  $name (gpu $((g % gpus)))"
      if CUDA_VISIBLE_DEVICES=$((g % gpus)) bash -c "$job" > "$LOGS/$name.log" 2>&1 < /dev/null; then
        echo "$(date +%T) done   $name"
      else
        echo "$(date +%T) FAILED $name, see runs/logs/$name.log"
      fi
    done &
    pids+=($!)
  done
  wait "${pids[@]}"
}

results() { "$ROOT/.venv-eva/bin/python" "$ROOT/src/tables.py"; }

case $cmd in

setup)
  command -v uv > /dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
  mkdir -p vendor
  fetch() {   # name url commit: the pipeline at its pinned commit with our patch applied, and its own environment
    if [ ! -d "vendor/$1" ]; then
      rm -rf "vendor/$1.tmp"
      git clone -q "$2" "vendor/$1.tmp"
      git -C "vendor/$1.tmp" checkout -q "$3"
      git -C "vendor/$1.tmp" apply --check "$ROOT/patches/$1.patch"
      git -C "vendor/$1.tmp" apply "$ROOT/patches/$1.patch"
      mv "vendor/$1.tmp" "vendor/$1"
    fi
    if [ ! -e ".venv-$1/installed" ]; then
      uv venv -q --clear ".venv-$1" --python 3.11
      uv pip install -q --python ".venv-$1/bin/python" -b envs/build-constraints.txt -r "envs/$1.txt"
      touch ".venv-$1/installed"
    fi
    echo "ok  vendor/$1 at ${3:0:7} + patches/$1.patch, .venv-$1"
  }
  fetch eva "$EVA_URL" "$EVA_COMMIT"
  fetch mai "$MAI_URL" "$MAI_COMMIT"
  fetch adapter_plus "$AP_URL" "$AP_COMMIT"
  uv pip install -q --python .venv-adapter_plus/bin/python -b envs/build-constraints.txt --no-deps -e vendor/adapter_plus
  fetch vpt "$VPT_URL" "$VPT_COMMIT"
  # Mai et al.: pretrained ViT-B/16 (ImageNet-21k) where their code looks for it
  mkdir -p vendor/mai/pretrained_weights
  [ -f vendor/mai/pretrained_weights/ViT-B_16_in21k.npz ] || curl -fsSL -o vendor/mai/pretrained_weights/ViT-B_16_in21k.npz \
    https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz
  mkdir -p vendor/vpt/weights   # VPT: the same file under the name their code expects
  ln -sf ../../mai/pretrained_weights/ViT-B_16_in21k.npz vendor/vpt/weights/imagenet21k_ViT-B_16.npz
  .venv-eva/bin/python src/get_data.py "$DATA"
  echo "setup done"
  ;;

eva)
  # The pipeline's own runner does tuning (3 seeds), selection and refits (5 seeds) from one config per task.
  export PATH=$ROOT/.venv-eva/bin:$PATH   # the runner starts each run with "python"
  W=$ROOT/runs/eva/work
  mkdir -p "$W" "$ROOT/runs/eva/pca"
  printf 'vtab1k: %s\ntorch_home: %s\noutput_uri: %s\n' "$DATA" "$ROOT/runs/eva/torch_home" "$ROOT/runs/eva/pca" \
    > vendor/eva/src/static_config.yaml
  # pre-warm torch.hub cache in one process so parallel GPU runners do not race downloading DINOv2-g/14
  if [ ! -d "$ROOT/runs/eva/torch_home/hub/checkpoints" ]; then
    echo "$(date +%T) EVA: caching DINOv2-g/14 in runs/eva/torch_home"
    TORCH_HOME="$ROOT/runs/eva/torch_home" XFORMERS_DISABLED=true \
      python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')" > /dev/null
  fi
  mv "$W"/running/*.yaml "$W"/ 2> /dev/null || true   # runs cut off by an earlier stop start again
  queue() {   # config name task: put one config in the work area unless it is already there
    find "$W" -name "$2.yaml" -o -name "$2__*" | grep -q . || sed "s/TASK/$3/g" "configs/$1.yaml" > "$W/$2.yaml"
  }
  runners() {   # one runner per GPU on the shared work area, until it is empty
    local g pids=()
    for g in $(seq 0 $(($(nvidia-smi -L | wc -l) - 1))); do
      (cd vendor/eva/src && python main_runner.py --work_area "$W" --devices "$g" --num_workers 8 \
        --idling_tolerance 120 > "$LOGS/eva_runner_gpu$g.log" 2>&1) &
      pids+=($!)
    done
    wait "${pids[@]}"
  }
  case $ARM in *peft*)   # EVA first needs its PCA on each task
    for t in $TASK; do queue eva_pca "pca_$t" "$t"; done
    echo "$(date +%T) EVA: PCA"
    runners ;;
  esac
  for t in $TASK; do
    for a in $ARM; do
      case $a in
        original) queue eva_fft_original "fft_original_$t" "$t" ;;
        revised) queue eva_fft_revised "fft_revised_$t" "$t" ;;
        peft) queue eva_peft "eva_$t" "$t" ;;
      esac
    done
  done
  echo "$(date +%T) EVA: tuning, selection, refits (progress: runs/logs/eva_runner_gpu*.log, runs/eva/work/)"
  runners
  results
  ;;

mai)
  # One job per arm and task. Their defaults with only the experiment name, seed and data path replaced.
  mkdir -p runs/mai/config vendor/mai/tune_output
  for a in $ARM; do
    for s in 42 43 44; do
      sed -e "s|^experiment_name:.*|experiment_name: ${a}_s$s|" -e "s|^random_seed:.*|random_seed: $s|" \
        -e "s|^data_path:.*|data_path: $DATA|" vendor/mai/experiment/config/default_vtab_processed.yml \
        > "runs/mai/config/${a}_s$s.yml"
      mkdir -p "runs/mai/${a}_s$s"   # their code writes to tune_output/<experiment name>; keep it under runs/
      ln -sfn "$ROOT/runs/mai/${a}_s$s" "vendor/mai/tune_output/${a}_s$s"
    done
  done
  for t in $TASK; do for a in $ARM; do printf '%s\t%s\n' "mai_${a}_$t" "'$ROOT/run.sh' _mai $a $t"; done; done | pool
  results
  ;;

_mai)
  # As upstream: main_tune.py tunes on train800 / val200 and does the final run at seed 42. Seeds 43 and 44 reuse that
  # tuning: with tune_summary.csv in place, main_tune.py goes straight to the final run.
  cd vendor/mai
  export PATH=$ROOT/.venv-mai/bin:$PATH
  export NVIDIA_TF32_OVERRIDE=1   # speed; set for every Mai et al. run in the paper
  C=experiment/config
  case $arm in
    original) method=$C/method/full.yml lrwd=$C/lr_wd_vtab_processed.yml name=full ;;
    revised) method=$ROOT/configs/mai_full_revised.yml lrwd=$ROOT/configs/mai_lr_wd_revised.yml name=full_revised ;;
    peft) method=$C/method/lora.yml lrwd=$C/lr_wd_vtab_processed.yml name=lora ;;
  esac
  for seed in 42 43 44; do
    out=tune_output/${arm}_s$seed/processed_vtab/$task/$name
    [ -f "$out/final_result.json" ] && continue
    if [ $seed != 42 ]; then
      mkdir -p "$out"
      cp "tune_output/${arm}_s42/processed_vtab/$task/$name/tune_summary.csv" "$out/"
    fi
    python main_tune.py --data "processed_vtab-$task" --default "$ROOT/runs/mai/config/${arm}_s$seed.yml" \
      --tune "$method" --lrwd "$lrwd"
  done
  ;;

adapter_plus)
  for t in $TASK; do
    for a in $ARM; do printf '%s\t%s\n' "adapter_plus_${a}_$t" "'$ROOT/run.sh' _adapter_plus $a $t"; done
  done | pool
  results
  ;;

_adapter_plus)
  # original: their FFT config (lr 1e-4), three seeds.
  # peft:     Adapter+ rank picked on val200 (r in {1, 2, 4, 8, 16, 32}, seed 18), then three seeds.
  # revised:  their FFT config plus the head rate; the backbone rate is picked on val200 (seed 18), then three seeds.
  cd vendor/adapter_plus
  export PATH=$ROOT/.venv-adapter_plus/bin:$PATH
  out=$ROOT/runs/adapter_plus/$arm/$task
  case $task in   # this repository's names for the tasks
    cifar) name=cifar100 ;; oxford_flowers102) name=flowers102 ;; oxford_iiit_pet) name=pet ;;
    patch_camelyon) name=camelyon ;; diabetic_retinopathy) name=retinopathy ;; clevr_dist) name=clevr_distance ;;
    dsprites_loc) name=dsprites_position ;; dsprites_ori) name=dsprites_orientation ;;
    smallnorb_azi) name=smallnorb_azimuth ;; smallnorb_ele) name=smallnorb_elevation ;; *) name=$task ;;
  esac
  train() {   # output-dir overrides...: one run of their train.py, skipped if it finished before
    local dir=$1
    shift
    [ -e "$dir/done" ] && return
    rm -rf "$dir"
    python train.py "$@" "data.dataset=$name" "data.data_dir=$DATA" hydra.mode=RUN "hydra.run.dir=$dir"
    touch "$dir/done"
  }
  case $arm in
    original) config="+experiment=vtab/finetune" ;;
    peft)
      for r in $AP_RANKS; do
        train "$out/tune_r$r" +experiment=vtab/adapter_plus_dim8 "adapter.dim=$r" \
          seed=18 data.train_split=train data.val_split=val
      done
      # highest val200 accuracy; ties go to the smaller rank
      r=$(python - "$out" $AP_RANKS << 'EOF'
import csv, sys
def val_acc(r):
    rows = csv.DictReader(open(f"{sys.argv[1]}/tune_r{r}/logs/metrics.csv"))
    return [float(row["val/accuracy"]) for row in rows if row.get("val/accuracy")][-1]
print(max(sys.argv[2:], key=val_acc))
EOF
      )
      echo "picked adapter rank $r"
      echo "$r" > "$out/picked_r.txt"
      config="+experiment=vtab/adapter_plus_dim8 adapter.dim=$r"
      ;;
    revised)
      for lr in $AP_LRS; do
        train "$out/tune_lr$lr" +experiment=vtab/finetune "+train.head_lr=$AP_HEAD_LR" "train.optimizer.lr=$lr" \
          seed=18 data.train_split=train data.val_split=val
      done
      # highest val200 accuracy; ties go to the lower rate
      lr=$(python - "$out" $AP_LRS << 'EOF'
import csv, sys
def val_acc(lr):
    rows = csv.DictReader(open(f"{sys.argv[1]}/tune_lr{lr}/logs/metrics.csv"))
    return [float(r["val/accuracy"]) for r in rows if r.get("val/accuracy")][-1]
print(max(sys.argv[2:], key=val_acc))
EOF
      )
      echo "picked backbone lr $lr"
      echo "$lr" > "$out/picked_lr.txt"
      config="+experiment=vtab/finetune +train.head_lr=$AP_HEAD_LR train.optimizer.lr=$lr"
      ;;
  esac
  for seed in 18 45 25; do train "$out/seed$seed" $config "seed=$seed"; done
  ;;

vpt)
  mkdir -p runs/vpt
  ln -sfn "$ROOT/runs/vpt" vendor/vpt/output
  echo "$(date +%T) VPT: tuning"
  for t in $TASK; do
    for a in $ARM; do
      # their code skips a run whose folder exists, so remove the folders of runs that were cut off
      mkdir -p "runs/vpt/${a}_val/vtab-$t" "runs/vpt/${a}_finalfinal/vtab-$t"
      find "runs/vpt/${a}_val/vtab-$t" "runs/vpt/${a}_finalfinal/vtab-$t" -type d -name 'run[0-9]*' \
        ! -exec test -e '{}/eval_results.pth' \; -prune -exec rm -rf {} +
      case $a in   # their FFT grid has the same four values, but AdamW applies 0.01 for the first three and 0 means SGD
        peft) wds="0.01 0.001 0.0001 0.0" ;; original) wds="0.01 0.0" ;; *) wds=0.01 ;;
      esac
      for wd in $wds; do printf '%s\t%s\n' "vpt_${a}_${t}_tune_wd$wd" "'$ROOT/run.sh' _vpt $a $t tune $wd"; done
    done
  done | pool
  echo "$(date +%T) VPT: selection and refits"
  for t in $TASK; do
    for a in $ARM; do printf '%s\t%s\n' "vpt_${a}_${t}_refit" "'$ROOT/run.sh' _vpt $a $t refit"; done
  done | pool
  results
  ;;

_vpt)
  # original:  their FFT as released, with the duplicate configurations of their grid run once.
  # corrected: the same rates, with the input normalization of the checkpoint, a small head initialization and AdamW at 0.01 only.
  # head_lr, lower_lr, both: corrected plus separate head rate, our backbone rates, or both (tables.py picks the 16-config revised FFT across these four).
  # peft:      VPT-deep, corrected, their full learning rate and weight decay grid at their published prompt lengths.
  stage=$3 wds=${4:-0.01}
  cd vendor/vpt
  export PATH=$ROOT/.venv-vpt/bin:$PATH
  export NVIDIA_TF32_OVERRIDE=1               # speed; set for every VPT run in the paper
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # their code reads back its own result files with torch.load
  case $task in   # number of classes, prompt length (VPT paper, Table 13)
    cifar) n=100 p=10 ;; caltech101) n=102 p=10 ;; dtd) n=47 p=10 ;; oxford_flowers102) n=102 p=1 ;;
    oxford_iiit_pet) n=37 p=1 ;; svhn) n=10 p=50 ;; sun397) n=397 p=5 ;; patch_camelyon) n=2 p=100 ;;
    eurosat) n=10 p=100 ;; resisc45) n=45 p=10 ;; diabetic_retinopathy) n=5 p=1 ;; clevr_count) n=8 p=50 ;;
    clevr_dist) n=6 p=200 ;; dmlab) n=6 p=100 ;; kitti) n=4 p=50 ;; dsprites_loc) n=16 p=10 ;;
    dsprites_ori) n=16 p=50 ;; smallnorb_azi) n=18 p=200 ;; smallnorb_ele) n=9 p=200 ;;
  esac
  config=configs/base-finetune.yaml lrs="0.005 0.001 0.0005 0.0001" searched=4 batch=128 opts=(MODEL.MODEL_ROOT weights)
  case $arm in lower_lr | both) lrs=$VPT_LRS ;; esac
  case $arm in head_lr | both) opts+=(SOLVER.HEAD_LR "$VPT_HEAD_LR") ;; esac
  case $arm in lower_lr | head_lr | both) searched=4 ;; esac
  if [ "$arm" = peft ]; then
    config=configs/base-prompt.yaml lrs="50 25 10 5 2.5 1 0.5 0.25 0.1 0.05" searched=40
    opts+=(MODEL.PROMPT.NUM_TOKENS $p MODEL.PROMPT.DEEP True MODEL.PROMPT.DROPOUT 0.1)
    [ $p -lt 100 ] || batch=64   # as in the VPT paper, Table 8
  fi
  [ "$arm" = original ] && searched=8
  [ "$arm" = original ] || opts+=(DATA.IMG_MEAN "[0.5,0.5,0.5]" DATA.IMG_STD "[0.5,0.5,0.5]" MODEL.HEAD_INIT_STD 0.02)
  if [ "$stage" = refit ]; then   # select only from a complete search
    found=$(find "output/${arm}_val/vtab-$task/" -name eval_results.pth | wc -l)
    [ "$found" -eq $searched ] || { echo "$found of $searched tuning runs finished"; exit 1; }
  fi
  python tune_vtab.py --config-file $config --lrs $lrs --wds $wds --stage "$stage" \
    OUTPUT_DIR "output/$arm" DATA.NAME "vtab-$task" DATA.DATAPATH "$DATA" DATA.NUMBER_CLASSES $n \
    DATA.FEATURE sup_vitb16_imagenet21k DATA.BATCH_SIZE $batch "${opts[@]}"
  ;;

scratch)
  for t in $TASK; do
    printf '%s\t%s\n' "scratch_$t" \
      "'$ROOT/.venv-eva/bin/python' '$ROOT/src/scratch.py' --data '$DATA' --task $t --out '$ROOT/runs/scratch' --compile"
  done | pool
  results
  ;;

*)
  sed -n '2,13p' "$0"
  ;;
esac
