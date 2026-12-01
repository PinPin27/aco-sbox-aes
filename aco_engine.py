import time
import numpy as np
import pandas as pd

# ---------- GF(2^8) dengan polinomial x^8 + x^4 + x^3 + x + 1 (0x11B) ----------
POLY = 0x11B
X = np.arange(256, dtype=np.int64)
BITS = np.arange(8, dtype=np.int64)
PAR = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.int64)


def gf_mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= POLY
        b >>= 1
    return r


def gf_inv_table() -> np.ndarray:
    inv = [0] * 256
    for a in range(1, 256):
        r, base, e = 1, a, 254
        while e:
            if e & 1:
                r = gf_mul(r, base)
            base = gf_mul(base, base)
            e >>= 1
        inv[a] = r
    return np.array(inv, dtype=np.int64)


INV = gf_inv_table()
H = (1 - 2 * PAR[np.bitwise_and.outer(X, X)]).astype(np.float64)
MASKS = np.arange(1, 256, dtype=np.int64)
PAIRS = [(1 << j) | (1 << k) for j in range(8) for k in range(j + 1, 8)]

# Preset Affine Matrices & Constants
K_AES_STR = [
    "10001111", "11000111", "11100011", "11110001",
    "11111000", "01111100", "00111110", "00011111",
]
K44_STR = [
    "01010111", "10101011", "11010101", "11101010",
    "01110101", "10111010", "01011101", "10101110",
]
ACO1_ROWS = [13, 240, 88, 136, 129, 144, 242, 188]
ACO1_C = 205  # 0xCD

SBOX_ACO_PRESET = np.array([
    205, 220, 42, 148, 173, 45, 115, 134, 62, 214, 147, 113, 19, 162, 35, 161,
    46, 146, 56, 87, 77, 211, 73, 48, 224, 180, 72, 125, 8, 139, 255, 83,
    36, 5, 160, 68, 253, 150, 120, 237, 96, 0, 92, 187, 233, 10, 181, 49,
    3, 27, 145, 69, 4, 117, 136, 203, 21, 121, 15, 20, 127, 207, 241, 183,
    54, 25, 57, 153, 18, 248, 197, 213, 37, 200, 41, 122, 236, 159, 47, 81,
    174, 97, 93, 188, 135, 142, 231, 78, 166, 165, 79, 85, 124, 191, 88, 251,
    234, 33, 168, 198, 23, 52, 40, 218, 212, 91, 192, 202, 184, 128, 30, 53,
    51, 195, 1, 167, 43, 131, 222, 229, 210, 175, 151, 12, 228, 152, 38, 119,
    102, 227, 242, 55, 16, 254, 95, 172, 13, 157, 65, 11, 133, 141, 143, 116,
    219, 132, 169, 84, 26, 250, 182, 239, 194, 170, 140, 186, 201, 155, 171, 28,
    137, 163, 67, 32, 106, 158, 217, 6, 206, 252, 107, 70, 61, 99, 215, 9,
    193, 179, 118, 238, 58, 63, 34, 190, 101, 123, 110, 244, 14, 31, 246, 189,
    17, 130, 82, 164, 90, 22, 50, 144, 105, 223, 60, 76, 247, 89, 249, 114,
    98, 29, 185, 24, 225, 75, 243, 126, 80, 235, 240, 7, 204, 216, 209, 149,
    2, 208, 86, 111, 176, 129, 44, 232, 64, 199, 71, 226, 112, 109, 103, 66,
    177, 94, 100, 104, 196, 74, 156, 59, 138, 221, 178, 245, 108, 230, 154, 39,
], dtype=np.int64)


def rows_from_strings(rows: list[str]) -> list[int]:
    return [sum(int(ch) << j for j, ch in enumerate(r)) for r in rows]


def rows_to_bit_matrix(rows: list[int]) -> np.ndarray:
    return np.array([[(r >> j) & 1 for j in range(8)] for r in rows], dtype=np.int64)


def build_sbox(rows: list[int], c: int) -> np.ndarray:
    """B(x) = K . x^-1 + C (mod 2)."""
    v = INV[X]
    out = np.zeros(256, dtype=np.int64)
    for i in range(8):
        out |= PAR[v & rows[i]] << i
    return out ^ c


def is_invertible(rows: list[int]) -> bool:
    r = list(rows)
    for col in range(8):
        p = next((i for i in range(col, 8) if (r[i] >> col) & 1), None)
        if p is None:
            return False
        r[col], r[p] = r[p], r[col]
        for i in range(8):
            if i != col and (r[i] >> col) & 1:
                r[i] ^= r[col]
    return True


def is_balanced(S: np.ndarray) -> bool:
    return all(int(((S >> b) & 1).sum()) == 128 for b in range(8))


def is_bijective(S: np.ndarray) -> bool:
    return len(set(S.tolist())) == 256


def walsh(S: np.ndarray) -> np.ndarray:
    F = 1 - 2 * PAR[np.bitwise_and.outer(S, MASKS)]
    return H @ F.astype(np.float64)


def nl_lap_bicnl(S: np.ndarray) -> tuple[float, float, float]:
    W = np.abs(walsh(S))
    nl_each = 128 - W.max(0) / 2
    NL = float(nl_each.min())
    LAP = float(W.max() / 512)
    BICNL = float(np.mean([nl_each[m - 1] for m in PAIRS]))
    return NL, BICNL, LAP


def sac_matrix(S: np.ndarray) -> np.ndarray:
    D = S[None, :] ^ S[X[None, :] ^ (1 << BITS)[:, None]]
    B = (D[:, :, None] >> BITS[None, None, :]) & 1
    return B.mean(axis=1)


def bic_sac_matrix(S: np.ndarray) -> np.ndarray:
    D = S[None, :] ^ S[X[None, :] ^ (1 << BITS)[:, None]]
    B = ((D[:, :, None] >> BITS[None, None, :]) & 1).astype(np.int8)
    xor_jk = B[:, :, :, None] ^ B[:, :, None, :]
    M = xor_jk.mean(axis=(0, 1)).astype(np.float64)
    np.fill_diagonal(M, np.nan)
    return M


def dap(S: np.ndarray) -> float:
    best = 0
    for dx in range(1, 256):
        best = max(best, int(np.bincount(S ^ S[X ^ dx], minlength=256).max()))
    return float(best / 256)


def evaluate(S: np.ndarray, full: bool = True) -> tuple[dict, np.ndarray, np.ndarray]:
    S = np.asarray(S, dtype=np.int64)
    NL, BICNL, LAP = nl_lap_bicnl(S)
    SM = sac_matrix(S)
    BM = bic_sac_matrix(S)
    SAC = float(SM.mean())
    BSAC = float(np.nanmean(BM))
    r = {
        "NL": NL,
        "SAC": SAC,
        "BIC_NL": BICNL,
        "BIC_SAC": BSAC,
        "LAP": LAP,
        "DAP": dap(S) if full else np.nan,
        "S": (abs(SAC - 0.5) + abs(BSAC - 0.5)) / 2,
        "SV": (120 - NL) + abs(0.5 - SAC) + (120 - BICNL) + abs(0.5 - BSAC),
    }
    return r, SM, BM


# ---------- Ant Colony Optimization & Random Search ----------
def bits_to_params(bits: np.ndarray) -> tuple[list[int], int]:
    rows = [int("".join(map(str, bits[8 * i : 8 * i + 8][::-1])), 2) for i in range(8)]
    c = int("".join(map(str, bits[64:][::-1])), 2)
    return rows, c


def cost(S: np.ndarray) -> float:
    NL, _, _ = nl_lap_bicnl(S)
    s = (abs(sac_matrix(S).mean() - 0.5) + abs(np.nanmean(bic_sac_matrix(S)) - 0.5)) / 2
    return float(s + (112 - NL) * 0.01 if NL < 112 else s)


def aco_search(
    n_ants: int = 30,
    n_iter: int = 60,
    rho: float = 0.15,
    tau_min: float = 0.1,
    tau_max: float = 5.0,
    seed: int = 42,
    progress_callback=None,
) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    NB = 72
    tau = np.ones((NB, 2), dtype=np.float64)
    best = {"f": np.inf}
    hist = []
    pool = {}
    n_eval = 0

    for it in range(n_iter):
        it_best = None
        for _ in range(n_ants):
            while True:
                p1 = tau[:, 1] / (tau[:, 0] + tau[:, 1])
                bits = (rng.random(NB) < p1).astype(int)
                rows, c = bits_to_params(bits)
                if not is_invertible(rows):
                    continue
                S = build_sbox(rows, c)
                if is_balanced(S) and is_bijective(S):
                    break
            n_eval += 1
            f = cost(S)
            pool[tuple(S.tolist())] = (f, rows, c)
            if it_best is None or f < it_best[0]:
                it_best = (f, bits, rows, c, S)

        f, bits, rows, c, S = it_best
        if f < best["f"]:
            best = {"f": f, "bits": bits.copy(), "rows": rows, "c": c, "S": S.copy()}

        tau *= (1.0 - rho)
        for b in (bits, best["bits"]):
            tau[np.arange(NB), b] += 1.0 / (1.0 + 500.0 * f)
        tau = np.clip(tau, tau_min, tau_max)
        hist.append(best["f"])

        if progress_callback is not None:
            progress_callback(it + 1, n_iter, best["f"])

    top = sorted(pool.items(), key=lambda kv: kv[1][0])[:5]
    top_list = []
    for idx, (k, (f_val, rows, c)) in enumerate(top, 1):
        S_cand = np.array(k, dtype=np.int64)
        metrics, SM, BM = evaluate(S_cand, full=True)
        metrics["C"] = c
        metrics["Balance"] = is_balanced(S_cand)
        metrics["Bijective"] = is_bijective(S_cand)
        top_list.append({
            "name": f"ACO-{idx}",
            "S": S_cand,
            "rows": rows,
            "c": c,
            "metrics": metrics,
            "SM": SM,
            "BM": BM,
        })

    return {
        "best": best,
        "hist": hist,
        "top": top_list,
        "n_eval": n_eval,
        "elapsed": time.time() - t0,
    }


def random_search(n_eval: int, n_ants: int = 30, seed: int = 7) -> tuple[list[float], float]:
    rng = np.random.default_rng(seed)
    rs_hist = []
    rs_best = np.inf
    n = 0
    while n < n_eval:
        bits = rng.integers(0, 2, 72)
        rows, c = bits_to_params(bits)
        if not is_invertible(rows):
            continue
        S = build_sbox(rows, c)
        if not (is_balanced(S) and is_bijective(S)):
            continue
        n += 1
        rs_best = min(rs_best, cost(S))
        if n % n_ants == 0:
            rs_hist.append(rs_best)
    return rs_hist, float(rs_best)


def get_reference_table(sbox_name: str, metrics: dict) -> pd.DataFrame:
    ref = pd.DataFrame(
        [
            {"NL": 112.0, "SAC": 0.504883, "BIC_NL": 112.0, "BIC_SAC": 0.504604, "SV": 16.009487},
            {"NL": 112.0, "SAC": 0.500730, "BIC_NL": 112.0, "BIC_SAC": 0.502370, "SV": 16.003100},
            {"NL": 112.0, "SAC": 0.501465, "BIC_NL": 112.0, "BIC_SAC": 0.502999, "SV": 16.004460},
            {"NL": 112.0, "SAC": 0.500488, "BIC_NL": 112.0, "BIC_SAC": 0.505162, "SV": 16.005650},
            {"NL": 112.0, "SAC": 0.504883, "BIC_NL": 112.0, "BIC_SAC": 0.504604, "SV": 16.009487},
        ],
        index=["AES [1] (Jurnal)", "S-box44 Jurnal", "Razaq et al. [3]", "Ali et al. [7]", "Tolba et al. [25]"],
    )
    mine = pd.DataFrame(
        [{k: metrics[k] for k in ["NL", "SAC", "BIC_NL", "BIC_SAC", "SV"]}],
        index=[sbox_name],
    )
    return pd.concat([ref, mine]).sort_values("SV")


# ---------- AES-128 & Mode Operasi ----------
MUL = {k: np.array([gf_mul(x, k) for x in range(256)], dtype=np.uint8) for k in (2, 3, 9, 11, 13, 14)}
SHIFT = np.array([r + 4 * ((c + r) % 4) for c in range(4) for r in range(4)])
ISHIFT = np.argsort(SHIFT)


class AES128:
    def __init__(self, key: bytes, sbox):
        sbox_arr = np.array(sbox, dtype=np.uint8)
        if len(key) != 16:
            raise ValueError("Kunci AES-128 harus tepat 16 byte (32 karakter hex).")
        if sorted(sbox_arr.tolist()) != list(range(256)):
            raise ValueError("S-box harus merupakan permutasi bijektif 0..255.")
        self.sb = sbox_arr
        self.isb = np.zeros(256, dtype=np.uint8)
        self.isb[sbox_arr] = np.arange(256, dtype=np.uint8)
        self.rk = self._expand(key)

    def _expand(self, key: bytes) -> np.ndarray:
        w = [list(key[4 * i : 4 * i + 4]) for i in range(4)]
        rcon = 1
        for i in range(4, 44):
            t = list(w[i - 1])
            if i % 4 == 0:
                t = t[1:] + t[:1]
                t = [int(self.sb[b]) for b in t]
                t[0] ^= rcon
                rcon = gf_mul(rcon, 2)
            w.append([a ^ b for a, b in zip(w[i - 4], t)])
        return np.array([sum(w[4 * r : 4 * r + 4], []) for r in range(11)], dtype=np.uint8)

    @staticmethod
    def _mix(s: np.ndarray, m: tuple[int, int, int, int]) -> np.ndarray:
        c = s.reshape(-1, 4, 4)
        a0, a1, a2, a3 = (c[:, :, i] for i in range(4))
        f = lambda k, x: x if k == 1 else MUL[k][x]
        o = np.stack(
            [
                f(m[0], a0) ^ f(m[1], a1) ^ f(m[2], a2) ^ f(m[3], a3),
                f(m[3], a0) ^ f(m[0], a1) ^ f(m[1], a2) ^ f(m[2], a3),
                f(m[2], a0) ^ f(m[3], a1) ^ f(m[0], a2) ^ f(m[1], a3),
                f(m[1], a0) ^ f(m[2], a1) ^ f(m[3], a2) ^ f(m[0], a3),
            ],
            axis=2,
        )
        return o.reshape(-1, 16)

    def encrypt_blocks(self, B: np.ndarray) -> np.ndarray:
        s = B ^ self.rk[0]
        for r in range(1, 10):
            s = self._mix(self.sb[s][:, SHIFT], (2, 3, 1, 1)) ^ self.rk[r]
        return self.sb[s][:, SHIFT] ^ self.rk[10]

    def decrypt_blocks(self, B: np.ndarray) -> np.ndarray:
        s = B ^ self.rk[10]
        for r in range(9, 0, -1):
            s = self.isb[s[:, ISHIFT]] ^ self.rk[r]
            s = self._mix(s, (14, 11, 13, 9))
        return self.isb[s[:, ISHIFT]] ^ self.rk[0]


def pad_zero(data: np.ndarray) -> tuple[np.ndarray, int]:
    n = (-len(data)) % 16
    return np.concatenate([data, np.zeros(n, dtype=np.uint8)]).reshape(-1, 16), n


def ecb_encrypt(aes: AES128, data: np.ndarray) -> np.ndarray:
    B, _ = pad_zero(data)
    return aes.encrypt_blocks(B).reshape(-1)


def ecb_decrypt(aes: AES128, cipher: np.ndarray, orig_len: int) -> np.ndarray:
    return aes.decrypt_blocks(cipher.reshape(-1, 16)).reshape(-1)[:orig_len]


def ctr_crypt(aes: AES128, data: np.ndarray, nonce: bytes) -> np.ndarray:
    if len(nonce) != 8:
        raise ValueError("Nonce mode CTR harus tepat 8 byte (16 karakter hex).")
    B, _ = pad_zero(data)
    N = len(B)
    cnt = np.zeros((N, 16), dtype=np.uint8)
    cnt[:, :8] = np.frombuffer(nonce, dtype=np.uint8)
    idx = np.arange(N, dtype=np.uint64)
    for i in range(8):
        cnt[:, 15 - i] = ((idx >> np.uint64(8 * i)) & np.uint64(255)).astype(np.uint8)
    ks = aes.encrypt_blocks(cnt).reshape(-1)[: len(data)]
    return data ^ ks


# ---------- Evaluasi Keamanan Enkripsi Citra ----------
def shannon_entropy(v: np.ndarray) -> float:
    p = np.bincount(v, minlength=256) / len(v)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def corr_adj(im: np.ndarray, direction: str = "h") -> float:
    g = im[..., 0].astype(float) if im.ndim == 3 else im.astype(float)
    a, b = (g[:, :-1], g[:, 1:]) if direction == "h" else (g[:-1, :], g[1:, :])
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def npcr_uaci(c1: np.ndarray, c2: np.ndarray) -> tuple[float, float]:
    c1f = c1.astype(float)
    c2f = c2.astype(float)
    npcr = float((c1f != c2f).mean() * 100.0)
    uaci = float((np.abs(c1f - c2f) / 255.0).mean() * 100.0)
    return npcr, uaci


def generate_synthetic_image(size: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    scale = size / 256.0
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[..., 0] = (xx / scale).astype(np.uint8)
    arr[..., 1] = (yy / scale).astype(np.uint8)
    arr[..., 2] = 128
    cx, cy, r = int(128 * scale), int(128 * scale), int(70 * scale)
    arr[(xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2] = (255, 220, 0)
    arr[int(40 * scale) : int(90 * scale), int(30 * scale) : int(226 * scale)] = (20, 40, 200)
    return arr
