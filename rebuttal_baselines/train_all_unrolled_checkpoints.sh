#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cd "${repo_root}"

methods=(B8A B9A B10A)
seeds=(101 202 303)

checkpoint_dir() {
  local method="$1"
  local seed="$2"
  local method_dir

  case "${method}" in
    B8A) method_dir="custom_unrolled_af" ;;
    B9A) method_dir="fixed_mask_unrolled" ;;
    B10A) method_dir="custom_unfolded_ap" ;;
    *)
      echo "Internal error: unsupported method ${method}" >&2
      return 2
      ;;
  esac

  printf '%s\n' \
    "runs/rebuttal_baselines/unrolled_training_original/${method_dir}/seed_${seed}"
}

echo "Training nine baseline checkpoints (3 methods x 3 seeds)."
echo "The holdout is not accessed by this script."

completed=0
for method in "${methods[@]}"; do
  for seed in "${seeds[@]}"; do
    output_dir="$(checkpoint_dir "${method}" "${seed}")"
    checkpoint="${output_dir}/checkpoint.pt"
    manifest="${checkpoint}.manifest.json"
    report="${output_dir}/report.json"
    samples="${output_dir}/per_sample.csv"

    if [[ -f "${checkpoint}" && -f "${manifest}" && -f "${report}" && -f "${samples}" ]]; then
      echo "[SKIP] ${method} seed=${seed}: complete artifact set already exists."
      completed=$((completed + 1))
      continue
    fi

    if [[ -e "${checkpoint}" || -e "${manifest}" || -e "${report}" || -e "${samples}" ]]; then
      echo "[STOP] ${method} seed=${seed}: partial artifacts exist in ${output_dir}." >&2
      echo "Inspect them before retrying; this script will not overwrite research artifacts." >&2
      exit 3
    fi

    echo "[START] ${method} seed=${seed} ($((completed + 1))/9)"
    bash rebuttal_baselines/train_one_unrolled_checkpoint.sh "${method}" "${seed}"
    completed=$((completed + 1))
    echo "[DONE] ${method} seed=${seed} (${completed}/9)"
  done
done

echo "Training loop finished. Creating the frozen 9/9 acceptance lock."
python rebuttal_baselines/audit_unrolled_retraining.py
echo "Rechecking checkpoint bytes against the new acceptance lock."
python rebuttal_baselines/audit_unrolled_retraining.py --require-pass
echo "All nine baseline checkpoints passed the audit."
