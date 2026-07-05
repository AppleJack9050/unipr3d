#!/usr/bin/env bash
# End-to-end: UniPR-3D global-cosine similarity matrix, then Facility Location selection
# of three diverse subsets (300 / 332 / 364) from the same matrix.
#
# Usage:   ./run_all.sh [IMAGES_DIR]
#   IMAGES_DIR defaults to the Howchin-AlphLake drone set (589 images).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGES="${1:-/mnt/windows/2016-11-28_Howchin-AlphLake_Imagery-Files.beh/sfm/images}"
M="$ROOT/results_simmatrix"

echo "=== Step 1: UniPR-3D similarity matrix over: $IMAGES ==="
python "$ROOT/unipr3d_similarity.py" \
    --images_dir "$IMAGES" \
    --output_dir "$M" \
    --checkpoint "$ROOT/models/single_model.ckpt" \
    --repo_dir   "$ROOT/UniPR-3D" \
    --resize 392 518 \
    --extract_batch 4 \
    --num_workers 4 \
    --save_csv

echo
echo "=== Step 2: Facility Location selection (300 / 332 / 364) ==="
for K in 300 332 364; do
  echo "--- selecting $K ---"
  python "$ROOT/remove_redundant.py" \
      --matrix "$M" \
      -k "$K" \
      --method facility \
      --output_dir "$ROOT/subset_$K" \
      --images_dir "$IMAGES" \
      --export_dir "$ROOT/subset_$K/images" \
      --export_mode symlink
done

echo
echo "=== Done. Outputs ==="
echo "  matrix : $M/similarity_matrix.npy (+ image_order.txt)"
for K in 300 332 364; do
  echo "  k=$K   : $ROOT/subset_$K/  (selected_images.txt, selected_indices.npy, selection_report.csv, images/)"
done
