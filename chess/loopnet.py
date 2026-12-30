"""Looped, weight-tied chess evaluator in a chosen Clifford algebra Cl(p,q).

Board = 64 squares; each square holds C algebra elements (k real components each).
One step (weight-tied, applied n times, input re-injected every step = boundary condition):
    h <- h + dt * tanh( sum_d W_d (*) shift_d(h) + U (*) x + b )
Directions d: 8 king steps + 8 knight jumps. Off-board = 0 (Dirichlet boundary).
(*) is the algebra product. Real = Cl(0,0), complex = Cl(0,1), quaternion = Cl(0,2), Cl(3,0) = 8-dim multivectors.
Variant 'phase': complex algebra with W_d = W * u_d, where u_d = (dx + i dy)/|d| is the direction as a Gaussian-integer unit
(rotation equivariance built into the coupling; 16x fewer coupling params).
"""
import math, itertools, numpy as np, torch, torch.nn as nn, chess

DIRS = [(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1),
        (2,1),(1,2),(-1,2),(-2,1),(-2,-1),(-1,-2),(1,-2),(2,-1)]

def clifford_left_mult(p, q):
    """Left-multiplication matrices L[j] (k x k) for basis blades e_j of Cl(p,q): (e_j x)_a = sum_b L[j][a,b] x_b."""
    n = p + q; k = 2 ** n
    def mul(a, b):  # blades as bitmasks; returns (sign, blade)
        s = 1; x = a >> 1
        while x: s *= (-1) ** bin(x & b).count("1"); x >>= 1
        for i in range(n):
            if a & b & (1 << i): s *= (1 if i < p else -1)
        return s, a ^ b
    L = np.zeros((k, k, k), np.float32)
    for j in range(k):
        for b in range(k):
            s, a = mul(j, b); L[j, a, b] = s
    return torch.tensor(L)

ALGEBRAS = {"real": (0, 0), "complex": (0, 1), "quaternion": (0, 2), "cl30": (3, 0), "phase": (0, 1)}

class AlgLinear(nn.Module):
    """Algebra-valued linear map C_in -> C_out, expressed as a real (C_out*k, C_in*k) matrix."""
    def __init__(self, cin, cout, L, scale):
        super().__init__(); self.L = L; k = L.shape[0]
        self.W = nn.Parameter(torch.randn(cout, cin, k) * scale)
    def matrix(self):
        M = torch.einsum("oij,jab->oaib", self.W, self.L)   # (cout,k,cin,k)
        co, k, ci, _ = M.shape; return M.reshape(co * k, ci * k)

class LoopNet(nn.Module):
    def __init__(self, algebra="real", C=16):
        super().__init__()
        p, q = ALGEBRAS[algebra]; L = clifford_left_mult(p, q); k = L.shape[0]
        self.alg, self.C, self.k, self.D = algebra, C, k, C * k
        self.register_buffer("L", L)
        s = 1.0 / math.sqrt(C * k * 4)
        if algebra == "phase":
            self.Wc = AlgLinear(C, C, L, s)
            U = torch.tensor([[dx, dy] for dx, dy in DIRS], dtype=torch.float32)
            self.register_buffer("u", U / U.norm(dim=1, keepdim=True))
        else:
            self.Wd = nn.ModuleList([AlgLinear(C, C, L, s) for _ in DIRS])
        self.U = nn.Linear(12, self.D)          # real input lifted into the algebra channels
        self.dt = nn.Parameter(torch.tensor(0.5))
        self.out = nn.Linear(self.D, 1)
        self.skip = nn.Linear(12, 1, bias=False)   # material / boundary term: piece counts -> logit

    def coupling(self):
        if self.alg == "phase":
            M = self.Wc.matrix(); C = self.C
            Ms = []
            for ux, uy in self.u.tolist():   # complex unit u = ux + i uy, block-diag rotation on each channel
                R = torch.tensor([[ux, -uy], [uy, ux]], device=M.device)
                Ms.append(M @ torch.block_diag(*([R] * C)))
            return torch.stack(Ms)
        return torch.stack([w.matrix() for w in self.Wd])           # (16, D, D)

    def forward(self, x, n, all_loops=False):
        # x: (B, 8, 8, 12) side-to-move perspective
        B = x.shape[0]; D = self.D; Ms = self.coupling()
        inj = self.U(x)                                             # (B,8,8,D)
        h = torch.zeros(B, 8, 8, D, device=x.device)
        base = self.skip(x.sum(dim=(1, 2))).squeeze(-1); outs = []
        for _ in range(n):
            hp = nn.functional.pad(h, (0, 0, 2, 2, 2, 2))           # zero boundary
            m = 0
            for i, (dx, dy) in enumerate(DIRS):
                m = m + hp[:, 2 + dy:10 + dy, 2 + dx:10 + dx, :] @ Ms[i].T
            h = h + self.dt * torch.tanh(m + inj)
            if all_loops: outs.append(base + self.out(h.mean(dim=(1, 2))).squeeze(-1))
        if all_loops: return outs
        return base + self.out(h.mean(dim=(1, 2))).squeeze(-1)      # logit of side-to-move win prob

    def nparams(self): return sum(p.numel() for p in self.parameters())

PIECE_IDX = {(pt, c): (pt - 1) + (0 if c else 6) for pt in range(1, 7) for c in (True, False)}

def encode(board: chess.Board):
    """(8,8,12) planes from side-to-move perspective: own pieces first, board flipped for black."""
    a = np.zeros((8, 8, 12), np.float32); stm = board.turn
    for sq, pc in board.piece_map().items():
        r, f = chess.square_rank(sq), chess.square_file(sq)
        if not stm: r = 7 - r
        a[r, f, (pc.piece_type - 1) + (0 if pc.color == stm else 6)] = 1
    return a
