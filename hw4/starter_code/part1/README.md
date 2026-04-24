# Part 1: Fundamental Matrix, Camera Calibration, and Triangulation

This folder contains the implementation for:
- Fundamental matrix estimation (unnormalized and normalized 8-point algorithm)
- Camera calibration (DLT projection matrix estimation)
- Linear triangulation and reprojection evaluation

## Folder structure

- `main.py`: end-to-end pipeline for Part 1
- `camera.py`: core algorithms (`fit_fundamental_*`, `camera_calibration`, `triangulation`)
- `data/`: input images, matches, and 3D/camera files
- `results/`: saved visualizations
- `utils/`: I/O, plotting, and evaluation helpers

## Inputs

For each image set name `<name>` (supported: `lab`, `library`), the script expects:
- `data/<name>1.jpg`
- `data/<name>2.jpg`
- `data/<name>_matches.txt` with rows `[x1, y1, x2, y2]`

Additional inputs by mode:
- `lab`:
  - `data/lab_3d.txt` (used to calibrate cameras and compute 3D MSE)
- `library`:
  - `data/library1_camera.txt`
  - `data/library2_camera.txt`

## How to run

From this directory (`starter_code/part1`):

```bash
python3 main.py -i lab
python3 main.py -i library
```

Argument:
- `-i, --image_name` (default: `library`)

## What the script does

1. Loads image pair and matches.
2. Saves match visualization.
3. Estimates unnormalized fundamental matrix and reports epipolar MSE.
4. Estimates normalized fundamental matrix and reports epipolar MSE.
5. Camera projection matrices:
   - `lab`: estimated by DLT using 3D-2D correspondences.
   - `library`: loaded from provided camera files.
6. Triangulates 3D points from 2-view correspondences.
7. Reports:
   - `lab`: calibration MSE (both images), 3D triangulation MSE.
   - both datasets: 2D reprojection MSE for image 1 and image 2.

## Output files

Saved under `results/`:
- `<name>-matches.png`
- `<name>-F_unnorm.png`
- `<name>-F_norm.png`

Also printed to terminal:
- Fundamental matrices (unnormalized and normalized)
- Epipolar residual MSEs
- Camera projection matrices `P1`, `P2`
- Reprojection and triangulation errors

## Notes

- In `camera.py`, each estimated matrix is scale-normalized when possible so the reported values are consistent.
- `main.py` contains duplicated `case "library"` branches; this does not block execution for valid inputs (`lab` or `library`), but can be cleaned up later for readability.
