import torch
from torch import Tensor

def normalize_measurements(X: Tensor) -> Tensor:
    r'''
    x1(1)  x2(1)  x3(1) ... xN(1)
    y1(1)  y2(1)  y3(1) ... yN(1)
    ...
    x1(M)  x2(M)  x3(M) ... xN(M)
    y1(M)  y2(M)  y3(M) ... yN(M)
    '''
    num_frames = X.shape[0] // 2
    D = X.clone()
    means = []

    for i in range(num_frames):
        xy = D[2 * i:2 * i + 2]  # [2, N]
        mean = xy.mean(dim=1, keepdim=True)  # [2, 1]
        D[2 * i:2 * i + 2] = xy - mean
        means.append(mean)

    mean = torch.stack(means, dim=0)  # [M, 2, 1]
    return D, mean

def get_structure_and_motion(
    D: Tensor, 
    k: int = 3
) -> tuple[Tensor, Tensor]:
    U, S, Vh = torch.linalg.svd(D, full_matrices=False)

    Uk = U[:, :k]
    Sk = S[:k]
    Vhk = Vh[:k, :]

    sqrtSk = torch.diag(torch.sqrt(Sk))
    M = Uk @ sqrtSk
    S = sqrtSk @ Vhk
    return M, S

def get_Q(M) -> Tensor:
    def _constraint_row(p: Tensor, q: Tensor) -> Tensor:
        p1, p2, p3 = p
        q1, q2, q3 = q
        return torch.stack([
            p1 * q1,
            p1 * q2 + p2 * q1,
            p1 * q3 + p3 * q1,
            p2 * q2,
            p2 * q3 + p3 * q2,
            p3 * q3,
        ])

    num_frames = M.shape[0] // 2
    A_rows = []
    b_rows = []

    for i in range(num_frames):
        a = M[2 * i]      # first row of i-th 2x3 block
        b = M[2 * i + 1]  # second row of i-th 2x3 block

        # Orthographic constraints:
        # a C a^T = 1, b C b^T = 1, a C b^T = 0 where C = Q Q^T.
        A_rows.append(_constraint_row(a, a))
        b_rows.append(torch.tensor(1.0, dtype=M.dtype, device=M.device))

        A_rows.append(_constraint_row(b, b))
        b_rows.append(torch.tensor(1.0, dtype=M.dtype, device=M.device))

        A_rows.append(_constraint_row(a, b))
        b_rows.append(torch.tensor(0.0, dtype=M.dtype, device=M.device))

    A = torch.stack(A_rows, dim=0)  # [3M, 6]
    y = torch.stack(b_rows, dim=0)  # [3M]

    # Least-squares solve for symmetric C entries.
    c = torch.linalg.pinv(A) @ y

    C = torch.tensor([
        [c[0], c[1], c[2]],
        [c[1], c[3], c[4]],
        [c[2], c[4], c[5]],
    ], dtype=M.dtype, device=M.device)

    # Make C numerically symmetric/positive and recover Q from C = Q Q^T.
    C = 0.5 * (C + C.t())
    evals, evecs = torch.linalg.eigh(C)
    evals = torch.clamp(evals, min=1e-8)
    Q = evecs @ torch.diag(torch.sqrt(evals)) @ evecs.t()
    return Q
