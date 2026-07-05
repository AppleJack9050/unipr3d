# unipr3d — diverse-subset selection with UniPR-3D + Facility Location

Select maximally-diverse, redundancy-pruned image subsets (here **300 / 332 / 364** images) from a
larger set, using **UniPR-3D** descriptors for similarity. Two steps:

1. **`unipr3d_similarity.py`** — embed every image with **UniPR-3D** (a VGGT + DINOv2 / SALAD
   Visual Place Recognition model, https://github.com/dtc111111/UniPR-3D) and build an `N×N`
   cosine-similarity matrix in `[0, 1]` from its 17152-d global descriptors.
2. **`remove_redundant.py`** — greedily maximize the **Facility Location** submodular objective
   `f(S) = Σ_i max_{j∈S} S[i,j]` (CELF lazy-greedy, a `(1 − 1/e)` approximation) to keep the
   least-redundant subset of the requested size. *(Copied verbatim from `fol_sel/`; pure NumPy,
   model-agnostic.)*

This mirrors the sibling `fol_sel/` pipeline (FoL descriptors) and `elsevier_2026/` (Pair-VPR);
only the embedding model differs, so the matrix/selection format is interchangeable.

## Quick start

```bash
# one-shot: matrix once, then select 300/332/364
./run_all.sh /mnt/windows/2016-11-28_Howchin-AlphLake_Imagery-Files.beh/sfm/images
```

Or run the two steps manually:

```bash
# Step 1 — similarity matrix (writes results_simmatrix/similarity_matrix.npy + image_order.txt)
python unipr3d_similarity.py --images_dir <IMAGES> --output_dir results_simmatrix \
    --checkpoint models/single_model.ckpt --repo_dir UniPR-3D \
    --resize 392 518 --extract_batch 4 --save_csv

# Step 2 — selection (run per size; the matrix is reused)
python remove_redundant.py --matrix results_simmatrix -k 300 --method facility \
    --output_dir subset_300 --images_dir <IMAGES> \
    --export_dir subset_300/images --export_mode symlink
```

Each `subset_<K>/` gets: `selected_indices.npy`, `selected_images.txt`, `removed_images.txt`,
`selection_report.csv` (rank / image / marginal gain / cumulative objective), and `images/`
(symlinks to the kept files — use `--export_mode copy` for standalone files).

## Setup / requirements

```bash
git clone https://github.com/dtc111111/UniPR-3D.git UniPR-3D   # model code (vggt/ must be importable)
python -m pip install loralib                                   # the only missing base-env dep
```
The base conda env already has `torch 2.11+cu128` (required for the RTX 5090 — the repo
DOCKERFILE's torch 2.5.1+cu121 will **not** run on Blackwell), plus torchvision / huggingface_hub /
einops / Pillow / numpy / tqdm. `xformers`, `faiss`, `pytorch-metric-learning`, and
`pytorch-lightning` are **not** needed (forward-only; the vendored attention uses torch SDPA).

The single-frame checkpoint `single_model.ckpt` (~3.7 GB) auto-downloads from HF `dtc111/UniPR-3D`
on first run (or place it in `models/` yourself).

## Notes / design choices

- **Global cosine** similarity of UniPR-3D's 17152-d descriptor (geo 8448 + dino 8704). The
  descriptor has a *constant* L2 norm (SALAD normalizes each sub-block), so we L2-normalize the
  whole vector — cosine is then monotonically equivalent to the model's inner-product retrieval and
  maps cleanly to `[0, 1]`. The dim is read at runtime, never hardcoded.
- **Single-frame, per-image**: each image is fed as `[B, 1, 3, H, W]` (S=1) so there is **no
  cross-image attention** — exactly what redundancy removal needs.
- **`--resize 392 518`** is UniPR-3D's eval default (`eval_lora.py`).
- **Nested subsets**: greedy is prefix-consistent, so `top-300 ⊆ top-332 ⊆ top-364`. We run the
  selector three times only for clean per-subset output dirs.
- The `--verify` flag on `remove_redundant.py` cross-checks the lazy-greedy result against naive
  greedy. The selection report flags whether the kept subset is more diverse than the whole set.
