import torch
from torch import Tensor

def fit_fundamental_unnormalized(matches: Tensor) -> Tensor:
    r'''
    Fundamental matrix using unnormalized algorithm
    
    Arguments
    - `matches`: [`num_matches`, `4`]
    e.g. (x1, y1, x2, y2)
    the first two numbers is a point in the first image
    the last two numbers is a point in the second image
    
    Return
    - `F`: [`3`, `3`]
    '''
    x1, y1, x2, y2 = matches.t()

    # Build the linear system Af = 0 for the 8-point algorithm.
    A = torch.stack([
        x2 * x1,
        x2 * y1,
        x2,
        y2 * x1,
        y2 * y1,
        y2,
        x1,
        y1,
        torch.ones_like(x1),
    ], dim=1)

    # Solve for F from the nullspace of A.
    _, _, vh = torch.linalg.svd(A)
    F = vh[-1].reshape(3, 3)

    # Enforce rank-2 constraint on F.
    U, S, Vh = torch.linalg.svd(F)
    S[-1] = 0
    F = U @ torch.diag(S) @ Vh

    # Normalize scale for consistent reporting.
    if torch.abs(F[2, 2]) > 1e-12:
        F = F / F[2, 2]
    else:
        F = F / torch.linalg.norm(F)
    return F

def fit_fundamental_normalized(matches: Tensor) -> Tensor:
    r'''
    Fundamental matrix using normalized algorithm
    
    Arguments
    - `matches`: [`num_matches`, 4]
    e.g. (x1, y1, x2, y2)
    the first two numbers is a point in the first image
    the last two numbers is a point in the second image
    
    Return
    - `F`: [3, 3]
    '''
    def _normalize_points(pts: Tensor) -> tuple[Tensor, Tensor]:
        center = pts.mean(dim=0)
        pts_centered = pts - center
        d = torch.sqrt((pts_centered.square()).sum(dim=1)).mean()
        scale = torch.sqrt(torch.tensor(2.0, dtype=pts.dtype, device=pts.device)) / (d + 1e-12)

        T = torch.tensor([
            [scale, 0.0, -scale * center[0]],
            [0.0, scale, -scale * center[1]],
            [0.0, 0.0, 1.0],
        ], dtype=pts.dtype, device=pts.device)

        pts_h = torch.cat([pts, torch.ones((len(pts), 1), dtype=pts.dtype, device=pts.device)], dim=1)
        pts_norm_h = pts_h @ T.t()
        return pts_norm_h[:, :2], T

    pts1 = matches[:, :2]
    pts2 = matches[:, 2:]

    pts1_n, T1 = _normalize_points(pts1)
    pts2_n, T2 = _normalize_points(pts2)

    matches_n = torch.cat([pts1_n, pts2_n], dim=1)
    F_norm = fit_fundamental_unnormalized(matches_n)

    # Denormalize: x2^T F x1 = 0, with x1n=T1 x1 and x2n=T2 x2.
    F = T2.t() @ F_norm @ T1

    if torch.abs(F[2, 2]) > 1e-12:
        F = F / F[2, 2]
    else:
        F = F / torch.linalg.norm(F)
    return F

def camera_calibration(pts_3d: Tensor, pts_2d: Tensor) -> Tensor:
    r"""
    Camera Calibration

    Arguments
    - `pts_3d`: [`num_points`, `3`]
    - `pts_2d`: [`num_points`, `2`]

    Return
    - `projection`: [`3`, `4`]
    """
    N = len(pts_3d)
    X = torch.cat([
        pts_3d,
        torch.ones((N, 1), dtype=pts_3d.dtype, device=pts_3d.device)
    ], dim=1)
    x = pts_2d[:, 0]
    y = pts_2d[:, 1]

    zeros = torch.zeros_like(X)
    A_top = torch.cat([X, zeros, -x[:, None] * X], dim=1)
    A_bot = torch.cat([zeros, X, -y[:, None] * X], dim=1)
    A = torch.cat([A_top, A_bot], dim=0)

    _, _, vh = torch.linalg.svd(A)
    projection = vh[-1].reshape(3, 4)

    if torch.abs(projection[2, 3]) > 1e-12:
        projection = projection / projection[2, 3]
    else:
        projection = projection / torch.linalg.norm(projection)
    return projection

def triangulation(matches, proj1, proj2) -> Tensor:
    """
    Triangulation

    Arguments
    - `matches`: [`num_points`, `4`]
    - `proj1`: [`3`, `4`]
    - `proj2`: [`3`, `4`]

    Return
    - `X`: [`N`, `3`]
    """
    points_3d = []
    for match in matches:
        x1, y1, x2, y2 = match
        X = triangulation_single(x1, y1, x2, y2, proj1, proj2)
        points_3d.append(X)
    return torch.stack(points_3d, dim=0)

def triangulation_single(x1, y1, x2, y2, P1, P2) -> Tensor:
    """
    Return
    - `X`: [`3`]
    """
    A = torch.stack([
        x1 * P1[2] - P1[0],
        y1 * P1[2] - P1[1],
        x2 * P2[2] - P2[0],
        y2 * P2[2] - P2[1],
    ], dim=0)

    _, _, vh = torch.linalg.svd(A)
    X_h = vh[-1]
    X = X_h[:3] / (X_h[3] + 1e-12)
    return X
