# Part 2: Affine Factorization (Structure from Motion)

This folder contains an affine SfM pipeline using factorization:
- Normalize measurement matrix per frame
- Recover motion and structure by rank-3 SVD
- Resolve affine ambiguity with metric constraints
- Reproject points and evaluate per-frame MSE

## Folder structure

- `main.py`: end-to-end pipeline for Part 2
- `affine.py`: normalization, SVD factorization, and metric upgrade (`Q`) routines
- `data/`: measurement matrix and image frames
- `results/`: reconstructed structure plots, keypoint comparisons, and MSE curve
- `utils/`: I/O and visualization helpers

## Input

Required files in `data/`:
- `measurement_matrix.txt` with shape `[2F, N]`
- image sequence files `frame00000001.jpg`, `frame00000002.jpg`, ...

Notation used by code:
- `F`: number of frames
- `N`: number of tracked points
- `D in R^(2F x N)`: measurement matrix

## How to run

From this directory (`starter_code/part2`):

```bash
python3 main.py
```

No command-line arguments are required.

## What the script does

1. Loads the measurement matrix and all frames.
2. Normalizes each frame's coordinates by subtracting frame centroid.
3. Computes rank-3 factorization:
   - `D ~= M S`
   - `M in R^(2F x 3)`, `S in R^(3 x N)`
4. Solves for metric upgrade matrix `Q` from orthographic constraints.
5. Produces upgraded motion/structure:
   - `M_hat = M Q`
   - `S_hat = Q^{-1} S`
6. For each frame:
   - projects reconstructed points,
   - compares observed vs estimated keypoints,
   - prints frame MSE.
7. Saves all visual outputs.

## Output files

Saved under `results/`:
- `S1-1.png`, `S1-2.png`, `S1-3.png`: structure before metric upgrade
- `S2-1.png`, `S2-2.png`, `S2-3.png`: structure after metric upgrade
- `k00000001.png` ... `kXXXXXXXX.png`: per-frame keypoint comparisons
- `mse.png`: per-frame MSE curve

Also printed to terminal:
- One MSE value per frame

## Notes

- `get_Q` in `affine.py` solves for a symmetric matrix `C = Q Q^T` using least squares from block-wise orthographic constraints.
- Eigenvalues are clamped to a small positive value for numerical stability before reconstructing `Q`.
