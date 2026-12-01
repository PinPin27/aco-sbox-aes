import hashlib
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from aco_engine import (
    ACO1_C,
    ACO1_ROWS,
    AES128,
    K_AES_STR,
    SBOX_ACO_PRESET,
    aco_search,
    build_sbox,
    corr_adj,
    ctr_crypt,
    ecb_decrypt,
    ecb_encrypt,
    evaluate,
    generate_synthetic_image,
    get_reference_table,
    is_balanced,
    is_bijective,
    npcr_uaci,
    random_search,
    rows_from_strings,
    rows_to_bit_matrix,
    shannon_entropy,
)

st.set_page_config(
    page_title="Konstruksi S-Box Dinamis Berbasis ACO & Enkripsi Citra AES-128",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Custom CSS: Clean Light Palette, No Black Tabs, Neat Tables ----------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F6F6F6;
        color: #2A2924;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E6E6E3;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.4rem;
        max-width: 1280px;
    }
    .hero-card {
        position: relative;
        overflow: hidden;
        background-color: #FFFFFF;
        border: 1px solid #E6E6E3;
        border-radius: 14px;
        padding: 1.15rem 1.5rem 1.15rem 1.75rem;
        margin-bottom: 1.15rem;
    }
    .hero-card::before {
        content: "";
        position: absolute;
        left: 0;
        top: 0;
        bottom: 0;
        width: 5px;
        background-color: #F16639;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #2A2924;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .sidebar-card {
        background-color: #F9F9F8;
        border: 1px solid #E6E6E3;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
    }
    .sidebar-desc {
        font-size: 0.87rem;
        color: #575651;
        line-height: 1.55;
        margin: 0;
    }
    .badge-coral {
        display: inline-block;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: #FFF3EE;
        color: #F16639;
        border: 1px solid #F7C5B3;
        margin-right: 0.3rem;
        margin-bottom: 0.35rem;
    }
    .badge-neutral {
        display: inline-block;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: #F1F1EE;
        color: #2A2924;
        border: 1px solid #DCDCD7;
        margin-right: 0.3rem;
        margin-bottom: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E6E6E3;
        padding: 0.9rem 1.05rem;
        border-radius: 12px;
    }
    div[data-testid="stMetricLabel"] {
        color: #7A7974 !important;
        font-size: 0.83rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #2A2924 !important;
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: keep-all !important;
        line-height: 1.25 !important;
    }
    div[data-testid="stMetricDelta"] {
        color: #7A7974 !important;
        font-size: 0.79rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    div[data-testid="stMetricDelta"] svg {
        display: none !important;
    }
    /* Clean Light Tabs - No Black Background */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background-color: #FFFFFF;
        padding: 0.35rem 0.5rem;
        border-radius: 12px;
        border: 1px solid #E6E6E3;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 8px;
        padding: 0.45rem 0.95rem;
        color: #6E6D68 !important;
        font-weight: 600;
        border: none !important;
        box-shadow: none !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #F6F6F6 !important;
        color: #2A2924 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFF3EE !important;
        color: #F16639 !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #F16639 !important;
    }
    /* Styled Crisp HTML Tables */
    .clean-table-wrap {
        background-color: #FFFFFF;
        border: 1px solid #E6E6E3;
        border-radius: 12px;
        padding: 0.75rem;
        overflow-x: auto;
        margin-bottom: 0.75rem;
    }
    table.sbox-grid {
        width: 100%;
        border-collapse: collapse;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.84rem;
        text-align: center;
    }
    table.sbox-grid th {
        background-color: #F7F7F5;
        color: #7A7974;
        font-weight: 700;
        padding: 0.42rem 0.25rem;
        border: 1px solid #ECECE9;
    }
    table.sbox-grid td {
        padding: 0.42rem 0.25rem;
        border: 1px solid #EFEFEC;
        color: #2A2924;
        font-weight: 500;
    }
    table.sbox-grid tr:hover td {
        background-color: #FFF7F4;
    }
    table.sbox-grid td.row-idx {
        background-color: #F7F7F5;
        color: #7A7974;
        font-weight: 700;
    }
    table.sbox-grid td.bit-one {
        background-color: #FFF3EE;
        color: #F16639;
        font-weight: 700;
    }
    table.bench-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
        text-align: left;
    }
    table.bench-table th {
        background-color: #F7F7F5;
        color: #575651;
        font-weight: 700;
        padding: 0.6rem 0.85rem;
        border-bottom: 2px solid #E6E6E3;
    }
    table.bench-table td {
        padding: 0.55rem 0.85rem;
        border-bottom: 1px solid #EFEFEC;
        color: #2A2924;
    }
    table.bench-table tr.highlight-row td {
        background-color: #FFF7F4;
        font-weight: 700;
        color: #2A2924;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def derive_aes_key(raw_key: str, mode: str) -> bytes:
    cleaned = raw_key.strip()
    if not cleaned:
        raise ValueError("Kunci tidak boleh kosong.")
    if mode.startswith("Teks"):
        return hashlib.sha256(cleaned.encode("utf-8")).digest()[:16]
    key_b = bytes.fromhex(cleaned)
    if len(key_b) != 16:
        raise ValueError("Kunci mode Hex harus tepat 32 karakter hex (16 byte).")
    return key_b


def derive_ctr_nonce(raw_nonce: str, mode: str) -> bytes:
    cleaned = raw_nonce.strip()
    if not cleaned:
        raise ValueError("Nonce CTR tidak boleh kosong.")
    if mode.startswith("Teks"):
        return hashlib.sha256(cleaned.encode("utf-8")).digest()[:8]
    nonce_b = bytes.fromhex(cleaned)
    if len(nonce_b) != 8:
        raise ValueError("Nonce mode Hex harus tepat 16 karakter hex (8 byte).")
    return nonce_b


def render_sbox_html(sbox_arr: np.ndarray, is_hex: bool) -> str:
    grid = sbox_arr.reshape(16, 16)
    headers = "".join(f"<th>x{c:X}</th>" for c in range(16))
    rows_html = []
    for r in range(16):
        cells = [f"<td class='row-idx'>{r:X}x</td>"]
        for c in range(16):
            val = int(grid[r, c])
            txt = f"{val:02X}" if is_hex else f"{val}"
            cells.append(f"<td>{txt}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    return (
        "<div class='clean-table-wrap'>"
        "<table class='sbox-grid'>"
        f"<thead><tr><th></th>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def render_affine_k_html(k_mat: np.ndarray) -> str:
    headers = "".join(f"<th>x{j}</th>" for j in range(8))
    rows_html = []
    for i in range(8):
        cells = [f"<td class='row-idx'>y{i}</td>"]
        for j in range(8):
            bit = int(k_mat[i, j])
            cls = " class='bit-one'" if bit == 1 else ""
            cells.append(f"<td{cls}>{bit}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    return (
        "<div class='clean-table-wrap'>"
        "<table class='sbox-grid'>"
        f"<thead><tr><th></th>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def render_bench_html(df: pd.DataFrame, highlight_name: str) -> str:
    cols = list(df.columns)
    headers = "<th>Metode / S-Box</th>" + "".join(f"<th>{c}</th>" for c in cols)
    rows_html = []
    for idx_name, row in df.iterrows():
        cls = " class='highlight-row'" if idx_name == highlight_name else ""
        tds = f"<td>{idx_name}</td>" + "".join(f"<td>{row[c]}</td>" for c in cols)
        rows_html.append(f"<tr{cls}>{tds}</tr>")
    return (
        "<div class='clean-table-wrap'>"
        "<table class='bench-table'>"
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


@st.cache_data
def get_fixed_sbox_data():
    K_AES = rows_from_strings(K_AES_STR)
    S_aes = build_sbox(K_AES, 0x63)
    S_aco1 = SBOX_ACO_PRESET.copy()

    r_aes, sm_aes, bm_aes = evaluate(S_aes, full=True)
    r_aco1, sm_aco1, bm_aco1 = evaluate(S_aco1, full=True)

    return {
        "name": "ACO-1 (Optimal)",
        "S": S_aco1,
        "rows": ACO1_ROWS,
        "c": ACO1_C,
        "metrics": r_aco1,
        "SM": sm_aco1,
        "BM": bm_aco1,
        "aes_S": S_aes,
        "aes_metrics": r_aes,
    }


data = get_fixed_sbox_data()
active_name = data["name"]
active_S = data["S"]
active_rows = data["rows"]
active_c = data["c"]
active_metrics = data["metrics"]
active_SM = data["SM"]
active_BM = data["BM"]

if "aco_result" not in st.session_state:
    st.session_state["aco_result"] = None

# ---------- Left Sidebar: S-Box Info & Penjelasan Sistem ----------
with st.sidebar:
    st.markdown("### S-Box Aktif: ACO-1")
    fixed_pts = [x for x in range(256) if int(active_S[x]) == x]
    bal_ok = is_balanced(active_S)
    bij_ok = is_bijective(active_S)

    st.markdown(
        f"""
        <span class="badge-coral">Bijective: {bij_ok}</span>
        <span class="badge-coral">Balanced: {bal_ok}</span>
        <span class="badge-neutral">Fixed Points: {len(fixed_pts)}</span>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Konstanta Afin C: **{active_c}** (`0x{active_c:02X}`) | Polinomial: `0x11B`")

    st.markdown("---")
    st.markdown("### Penjelasan Sistem")
    st.markdown(
        """
        <div class="sidebar-card">
            <p class="sidebar-desc">
                Aplikasi ini mengimplementasikan <b>S-Box dinamis 16x16 (ACO-1)</b> yang dikonstruksi pada
                <b>Galois Field GF(2^8)</b> dengan polinomial tak tereduksi <code>0x11B</code> melalui optimasi
                matriks afin 8x8 dan konstanta aditif berbasis <b>Ant Colony Optimization (ACO)</b>.
            </p>
        </div>
        <div class="sidebar-card">
            <p class="sidebar-desc">
                <b>Fitur Utama:</b><br/>
                1. Simulasi konvergensi optimasi ACO.<br/>
                2. Inspeksi tabel S-Box, matriks afin K, serta heatmap SAC & BIC-SAC.<br/>
                3. Enkripsi dan dekripsi pesan teks maupun citra digital menggunakan <b>AES-128</b> mode <b>CTR</b> dan <b>ECB</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- Hero Header (Judul Saja) ----------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Konstruksi S-Box Dinamis Berbasis ACO & Enkripsi Citra AES-128</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- KPI Metrics Grid (2 Baris x 4 Kolom) ----------
aes_ref_metrics = data["aes_metrics"]
sac_imp = (aes_ref_metrics["SAC"] - active_metrics["SAC"]) / active_metrics["SAC"] * 100.0
bsac_imp = (aes_ref_metrics["BIC_SAC"] - active_metrics["BIC_SAC"]) / active_metrics["BIC_SAC"] * 100.0

row1_c1, row1_c2, row1_c3, row1_c4 = st.columns(4)
row1_c1.metric("Nonlinearity (NL)", f"{int(active_metrics['NL'])}", delta="Ideal: 112")
row1_c2.metric("SAC", f"{active_metrics['SAC']:.6f}", delta=f"Deviasi: {abs(active_metrics['SAC'] - 0.5):.6f}")
row1_c3.metric("BIC-NL", f"{active_metrics['BIC_NL']:.2f}", delta="Ideal: 112.00")
row1_c4.metric("BIC-SAC", f"{active_metrics['BIC_SAC']:.6f}", delta=f"Deviasi: {abs(active_metrics['BIC_SAC'] - 0.5):.6f}")

row2_c1, row2_c2, row2_c3, row2_c4 = st.columns(4)
row2_c1.metric("LAP", f"{active_metrics['LAP']:.6f}", delta="Linear Approx. Prob.")
row2_c2.metric("DAP", f"{active_metrics['DAP']:.6f}", delta="Diff. Approx. Prob.")
row2_c3.metric("Skor Objektif (S)", f"{active_metrics['S']:.7f}", delta="Target: mendekati 0")
row2_c4.metric("Strength Value (SV)", f"{active_metrics['SV']:.6f}", delta="Ideal: 16.000000")

st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

# ---------- Navigation Tabs ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "Analisis S-Box & Benchmark",
    "Simulasi AES-128 (Teks & NIST)",
    "Enkripsi Citra & Uji Keamanan",
    "Simulasi Optimasi ACO",
])

# ==================== TAB 1: S-BOX ANALYSIS & BENCHMARK ====================
with tab1:
    st.subheader("Tabel Substitusi 16x16 — ACO-1 (Optimal)")
    ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([2, 1, 1])
    fmt_mode = ctrl_c1.radio("Format Tampilan Tabel:", ["Hexadecimal (00-FF)", "Decimal (0-255)"], horizontal=True)

    grid = active_S.reshape(16, 16)
    csv_bytes = pd.DataFrame(grid).to_csv(header=False, index=False).encode("utf-8")
    ctrl_c2.download_button(
        "Unduh S-Box (.CSV)",
        data=csv_bytes,
        file_name="sbox_aco1.csv",
        mime="text/csv",
        use_container_width=True,
    )
    npy_buf = io.BytesIO()
    np.save(npy_buf, active_S)
    ctrl_c3.download_button(
        "Unduh S-Box (.NPY)",
        data=npy_buf.getvalue(),
        file_name="sbox_aco1.npy",
        mime="application/octet-stream",
        use_container_width=True,
    )

    st.markdown(render_sbox_html(active_S, is_hex=fmt_mode.startswith("Hex")), unsafe_allow_html=True)

    st.markdown("---")
    col_k, col_hm = st.columns([1, 1.15], gap="large")

    with col_k:
        st.subheader("Matriks Afin K (8x8)")
        k_mat = rows_to_bit_matrix(active_rows)
        st.markdown(render_affine_k_html(k_mat), unsafe_allow_html=True)
        st.caption(f"Vektor konstanta aditif C = **{active_c}** (`0x{active_c:02X}` / biner `{active_c:08b}`).")

    with col_hm:
        st.subheader("Heatmap Matriks SAC & BIC-SAC")
        hm_choice = st.radio("Pilih Matriks Distribusi Bit:", ["SAC Matrix (8x8)", "BIC-SAC Matrix (8x8)"], horizontal=True)
        mat_to_plot = active_SM if hm_choice.startswith("SAC") else active_BM
        fig_hm = px.imshow(
            mat_to_plot,
            text_auto=".5f",
            color_continuous_scale=["#FFFFFF", "#FAD5C8", "#F16639"],
            zmin=0.45,
            zmax=0.55,
            labels=dict(x="Bit Output", y="Bit Input / Pasangan", color="Probabilitas"),
        )
        fig_hm.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            height=340,
            margin=dict(l=10, r=10, t=15, b=10),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("---")
    st.subheader("Perbandingan Performa Kriptografis vs Literatur")
    cmp_df = get_reference_table(active_name, active_metrics)
    cmp_display = pd.DataFrame({
        "Nonlinearity (NL)": cmp_df["NL"].map(lambda v: f"{v:.0f}"),
        "SAC": cmp_df["SAC"].map(lambda v: f"{v:.6f}"),
        "BIC-NL": cmp_df["BIC_NL"].map(lambda v: f"{v:.2f}"),
        "BIC-SAC": cmp_df["BIC_SAC"].map(lambda v: f"{v:.6f}"),
        "Strength Value (SV)": cmp_df["SV"].map(lambda v: f"{v:.6f}"),
    }, index=cmp_df.index)
    st.markdown(render_bench_html(cmp_display, active_name), unsafe_allow_html=True)

    b1, b2 = st.columns(2)
    b1.info(f"**Peningkatan SAC terhadap AES Standar:** `{sac_imp:+.6f}%` (lebih dekat ke nilai ideal `0.500000`)")
    b2.info(f"**Peningkatan BIC-SAC terhadap AES Standar:** `{bsac_imp:+.6f}%` (lebih dekat ke nilai ideal `0.500000`)")

# ==================== TAB 2: AES-128 TEXT & NIST VECTOR ====================
with tab2:
    st.subheader("Uji Enkripsi & Dekripsi Pesan Teks (AES-128)")

    k_col1, k_col2 = st.columns([1.2, 1.8])
    key_mode_txt = k_col1.radio(
        "Format Kunci Enkripsi:",
        ["Teks / Passphrase Bebas", "Hexadecimal (32 karakter)"],
        key="txt_key_mode",
    )
    if key_mode_txt.startswith("Teks"):
        raw_key_txt = k_col2.text_input(
            "Masukkan Kunci Teks Bebas (contoh: rahasia123):",
            value="rahasia123",
            key="txt_key_pass",
        )
    else:
        raw_key_txt = k_col2.text_input(
            "Masukkan Kunci Hexadecimal (32 karakter Hex = 16 byte):",
            value="2b7e151628aed2a6abf7158809cf4f3c",
            key="txt_key_hex",
        )

    m_col1, m_col2 = st.columns([1.2, 1.8])
    mode_txt = m_col1.selectbox("Mode Operasi Blok:", ["CTR (Counter Mode)", "ECB (Electronic Codebook)"], key="txt_mode")
    if mode_txt.startswith("CTR"):
        raw_nonce_txt = m_col2.text_input(
            "Nonce Mode CTR (Teks bebas atau 16 karakter Hex):",
            value="nonce123",
            key="txt_nonce",
        )
    else:
        raw_nonce_txt = "nonce123"
        m_col2.caption("Mode ECB memproses setiap blok 16 byte secara independen tanpa memerlukan Nonce.")

    plain_msg = st.text_area(
        "Masukkan Pesan Plaintext:",
        value="Implementasi S-Box dinamis ACO-1 pada algoritma AES-128.",
        height=100,
    )

    if st.button("Enkripsi & Dekripsi Pesan", type="primary"):
        try:
            key_b = derive_aes_key(raw_key_txt, key_mode_txt)
            nonce_mode_auto = "Hex" if (len(raw_nonce_txt.strip()) == 16 and all(c in "0123456789abcdefABCDEF" for c in raw_nonce_txt.strip())) else "Teks"
            nonce_b = derive_ctr_nonce(raw_nonce_txt, nonce_mode_auto)

            cipher_engine = AES128(key_b, active_S)
            pt_bytes = np.frombuffer(plain_msg.encode("utf-8"), dtype=np.uint8)

            if mode_txt.startswith("CTR"):
                ct_bytes = ctr_crypt(cipher_engine, pt_bytes, nonce_b)
                dec_bytes = ctr_crypt(cipher_engine, ct_bytes, nonce_b)
            else:
                ct_bytes = ecb_encrypt(cipher_engine, pt_bytes)
                dec_bytes = ecb_decrypt(cipher_engine, ct_bytes, len(pt_bytes))

            st.caption(f"Kunci AES-128 16-byte aktif (Hex): `{key_b.hex()}`")
            st.markdown("**Ciphertext (Hexadecimal):**")
            st.code(bytes(ct_bytes).hex(), language="text")
            st.success(f"**Hasil Dekripsi:** {bytes(dec_bytes).decode('utf-8', errors='replace')}")
        except Exception as e:
            st.error(f"Terjadi kesalahan input: {e}")

    st.markdown("---")
    st.subheader("Validasi Vektor Uji Standar NIST FIPS-197")
    nist_key = bytes(range(16))
    nist_pt = np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"), dtype=np.uint8)[None]
    aes_std_obj = AES128(nist_key, data["aes_S"])
    aes_act_obj = AES128(nist_key, active_S)

    ct_std_hex = bytes(aes_std_obj.encrypt_blocks(nist_pt)[0]).hex()
    ct_act_hex = bytes(aes_act_obj.encrypt_blocks(nist_pt)[0]).hex()
    dec_ok = np.array_equal(aes_act_obj.decrypt_blocks(aes_act_obj.encrypt_blocks(nist_pt)), nist_pt)

    v1, v2, v3 = st.columns(3)
    v1.info(
        f"**NIST Vector (AES Standar)**\n\n`{ct_std_hex}`\n\n"
        f"Status: {'VALID' if ct_std_hex == '69c4e0d86a7b0430d8cdb78070b4c55a' else 'MISMATCH'}"
    )
    v2.info(f"**Output Enkripsi ({active_name})**\n\n`{ct_act_hex}`\n\nSubstitusi & Key Schedule Dinamis")
    v3.success(f"**Verifikasi Dekripsi Invers**\n\nPlaintext kembali 100% identik: **{dec_ok}**")

# ==================== TAB 3: IMAGE ENCRYPTION & SECURITY ====================
with tab3:
    st.subheader("Enkripsi Citra Digital & Analisis Keamanan Kriptografis")

    ic1, ic2 = st.columns([1.4, 1])
    up_img = ic1.file_uploader("Upload Citra Uji (PNG/JPG/BMP) atau gunakan citra sintetis:", type=["png", "jpg", "jpeg", "bmp"])
    max_dim = ic2.selectbox("Resolusi Maksimum Proses:", [128, 256, 384], index=1)

    ik1, ik2, ik3 = st.columns([1.1, 1.3, 1])
    img_key_mode = ik1.radio(
        "Format Kunci Citra:",
        ["Teks / Passphrase Bebas", "Hexadecimal (32 karakter)"],
        key="img_key_mode",
    )
    if img_key_mode.startswith("Teks"):
        raw_img_key = ik2.text_input("Kunci Citra (contoh: rahasia123):", value="rahasia123", key="img_key_pass")
    else:
        raw_img_key = ik2.text_input("Kunci Citra (32 Hex):", value="2b7e151628aed2a6abf7158809cf4f3c", key="img_key_hex")
    raw_img_nonce = ik3.text_input("Nonce CTR Citra:", value="nonce123", key="img_nonce")

    if up_img is not None:
        pil_img = Image.open(up_img).convert("RGB")
        pil_img.thumbnail((max_dim, max_dim))
        P = np.array(pil_img, dtype=np.uint8)
    else:
        P = generate_synthetic_image(size=max_dim)

    try:
        key_img = derive_aes_key(raw_img_key, img_key_mode)
        nonce_mode_img = "Hex" if (len(raw_img_nonce.strip()) == 16 and all(c in "0123456789abcdefABCDEF" for c in raw_img_nonce.strip())) else "Teks"
        nonce_img = derive_ctr_nonce(raw_img_nonce, nonce_mode_img)

        st.caption(f"Kunci AES-128 16-byte aktif (Hex): `{key_img.hex()}`")

        aes_c = AES128(key_img, active_S)
        aes_s = AES128(key_img, data["aes_S"])

        shape = P.shape
        flat = P.reshape(-1)
        n = len(flat)
        to_img = lambda v: v[:n].reshape(shape)

        C_ecb_std = ecb_encrypt(aes_s, flat)
        C_ecb = ecb_encrypt(aes_c, flat)
        C_ctr = ctr_crypt(aes_c, flat, nonce_img)

        D_ecb = ecb_decrypt(aes_c, C_ecb, n)
        D_ctr = ctr_crypt(aes_c, C_ctr, nonce_img)

        # Kunci beda 1 bit untuk NPCR & UACI
        key2 = bytearray(key_img)
        key2[0] ^= 1
        C_ecb_k2 = ecb_encrypt(AES128(bytes(key2), active_S), flat)
        C_ctr_k2 = ctr_crypt(AES128(bytes(key2), active_S), flat, nonce_img)

        # Uji kunci salah total
        wrong_dec = ctr_crypt(AES128(bytes(16), active_S), C_ctr, nonce_img)

        st.markdown("#### Visualisasi Hasil Enkripsi & Dekripsi")
        r1 = st.columns(3)
        r1[0].image(P, caption=f"1. Citra Asli ({shape[1]}x{shape[0]})", use_container_width=True)
        r1[1].image(to_img(C_ecb_std), caption="2. Cipher ECB - AES Standar", use_container_width=True)
        r1[2].image(to_img(C_ecb), caption=f"3. Cipher ECB - {active_name}", use_container_width=True)

        r2 = st.columns(3)
        r2[0].image(to_img(C_ctr), caption=f"4. Cipher CTR - {active_name}", use_container_width=True)
        r2[1].image(to_img(D_ecb), caption="5. Dekripsi ECB (Lossless)", use_container_width=True)
        r2[2].image(to_img(D_ctr), caption="6. Dekripsi CTR (Lossless)", use_container_width=True)

        mse_val = float(np.mean((P.astype(float) - to_img(D_ctr).astype(float)) ** 2))
        psnr_str = "Tak Hingga dB (Identik 100%)" if mse_val == 0 else f"{10 * np.log10(255**2 / mse_val):.2f} dB"

        s1, s2, s3 = st.columns(3)
        s1.success(f"Dekripsi ECB == Asli: **{np.array_equal(D_ecb, flat)}**")
        s2.success(f"Dekripsi CTR == Asli: **{np.array_equal(D_ctr, flat)}** | PSNR: **{psnr_str}**")
        s3.warning(f"Uji Kunci Salah Identik: **{np.array_equal(wrong_dec, flat)}**")

        st.markdown("#### Tabel Metrik Keamanan Citra (Entropi, Korelasi Piksel, NPCR & UACI)")
        sec_rows = []
        for label, c_vec, c2_vec in [
            ("Citra Asli (Plaintext)", flat, None),
            ("ECB - AES Standar", C_ecb_std[:n], None),
            (f"ECB - {active_name}", C_ecb[:n], C_ecb_k2[:n]),
            (f"CTR - {active_name}", C_ctr, C_ctr_k2),
        ]:
            im_c = c_vec.reshape(shape)
            ent_v = shannon_entropy(c_vec)
            ch_v = corr_adj(im_c, "h")
            cv_v = corr_adj(im_c, "v")
            row_dict = {
                "Entropi Shannon (Ideal ~ 8.0)": f"{ent_v:.6f}",
                "Korelasi Horizontal (Ideal ~ 0)": f"{ch_v:.6f}",
                "Korelasi Vertikal (Ideal ~ 0)": f"{cv_v:.6f}",
            }
            if c2_vec is not None:
                npcr_v, uaci_v = npcr_uaci(c_vec, c2_vec)
                row_dict["NPCR % (Sensitivitas Kunci)"] = f"{npcr_v:.4f}%"
                row_dict["UACI % (Sensitivitas Kunci)"] = f"{uaci_v:.4f}%"
            else:
                row_dict["NPCR % (Sensitivitas Kunci)"] = "-"
                row_dict["UACI % (Sensitivitas Kunci)"] = "-"
            sec_rows.append(pd.Series(row_dict, name=label))

        df_sec = pd.DataFrame(sec_rows)
        st.markdown(render_bench_html(df_sec, f"CTR - {active_name}"), unsafe_allow_html=True)

        st.markdown("#### Distribusi Histogram Intensitas Piksel")
        h1, h2, h3 = st.columns(3)
        for col_h, title_h, vec_h, color_h in [
            (h1, "Histogram Citra Asli", flat, "#2A2924"),
            (h2, "Histogram Cipher ECB", C_ecb[:n], "#8C8B86"),
            (h3, "Histogram Cipher CTR", C_ctr, "#F16639"),
        ]:
            counts = np.bincount(vec_h, minlength=256)
            fig_h = go.Figure(go.Bar(x=list(range(256)), y=counts, marker_color=color_h))
            fig_h.update_layout(
                title=title_h,
                xaxis_title="Nilai Piksel (0-255)",
                yaxis_title="Frekuensi",
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                height=280,
                margin=dict(l=15, r=15, t=40, b=20),
            )
            col_h.plotly_chart(fig_h, use_container_width=True)

        d1, d2 = st.columns(2)
        buf_c = io.BytesIO()
        Image.fromarray(to_img(C_ctr)).save(buf_c, format="PNG")
        d1.download_button(
            "Unduh Cipher Image CTR (.PNG)",
            data=buf_c.getvalue(),
            file_name="cipher_ctr.png",
            mime="image/png",
            use_container_width=True,
        )
        buf_d = io.BytesIO()
        Image.fromarray(to_img(D_ctr)).save(buf_d, format="PNG")
        d2.download_button(
            "Unduh Decrypted Image (.PNG)",
            data=buf_d.getvalue(),
            file_name="decrypted.png",
            mime="image/png",
            use_container_width=True,
        )

    except Exception as e:
        st.error(f"Periksa format kunci/nonce Anda: {e}")

# ==================== TAB 4: ACO OPTIMIZER ====================
with tab4:
    st.subheader("Simulasi Konvergensi Ant Colony Optimization (ACO)")
    st.write(
        "Simulasi pencarian kombinasi **72 bit parameter** (64 bit matriks afin invertible $K_{8\\times 8}$ dan 8 bit konstanta $C$) "
        "untuk meminimalkan fungsi objektif $S = \\frac{|SAC - 0.5| + |BIC\\text{-}SAC - 0.5|}{2}$ sekaligus mempertahankan $NL = 112$."
    )

    col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns(5)
    n_ants = col_p1.slider("Jumlah Semut (n_ants)", min_value=10, max_value=60, value=30, step=5)
    n_iter = col_p2.slider("Jumlah Iterasi (n_iter)", min_value=10, max_value=120, value=60, step=10)
    rho = col_p3.slider("Evaporasi Feromon (rho)", min_value=0.05, max_value=0.50, value=0.15, step=0.05)
    seed_aco = col_p4.number_input("Seed ACO", min_value=1, max_value=9999, value=42, step=1)
    run_rs = col_p5.checkbox("Bandingkan Random Search", value=True)

    if st.button("Jalankan Simulasi ACO", type="primary"):
        prog_bar = st.progress(0, text="Memulai koloni semut pada ruang pencarian GF(2^8)...")

        def on_step(it, total, best_f):
            prog_bar.progress(int(it / total * 100), text=f"Iterasi {it}/{total} | Skor objektif S terbaik = {best_f:.7f}")

        res = aco_search(
            n_ants=n_ants,
            n_iter=n_iter,
            rho=rho,
            seed=int(seed_aco),
            progress_callback=on_step,
        )
        if run_rs:
            prog_bar.progress(95, text="Menjalankan baseline Random Search dengan jumlah evaluasi yang sama...")
            rs_hist, rs_best = random_search(n_eval=res["n_eval"], n_ants=n_ants, seed=7)
            res["rs_hist"] = rs_hist
            res["rs_best"] = rs_best
        else:
            res["rs_hist"] = None
            res["rs_best"] = None

        prog_bar.progress(100, text=f"Selesai. {res['n_eval']} S-box valid dievaluasi dalam {res['elapsed']:.2f} detik.")
        st.session_state["aco_result"] = res
        st.success(
            f"Simulasi selesai: **{res['n_eval']}** S-box valid dievaluasi dalam **{res['elapsed']:.2f} detik** "
            f"dengan skor S terbaik = **{res['hist'][-1]:.7f}**."
        )

    if st.session_state["aco_result"] is not None:
        res = st.session_state["aco_result"]
        fig_conv = go.Figure()
        iters = list(range(1, len(res["hist"]) + 1))
        fig_conv.add_trace(
            go.Scatter(
                x=iters,
                y=res["hist"],
                mode="lines+markers",
                name="ACO (Ant Colony Optimization)",
                line=dict(color="#F16639", width=2.5),
            )
        )
        if res["rs_hist"]:
            fig_conv.add_trace(
                go.Scatter(
                    x=list(range(1, len(res["rs_hist"]) + 1)),
                    y=res["rs_hist"],
                    mode="lines",
                    name="Random Search (Baseline)",
                    line=dict(color="#2A2924", width=2, dash="dash"),
                )
            )
        fig_conv.update_layout(
            title="Kurva Konvergensi Nilai Objektif S (Skala Logaritmik)",
            xaxis_title=f"Iterasi (1 iterasi = {n_ants} evaluasi S-box valid)",
            yaxis_title="Nilai S Terbaik (log)",
            yaxis_type="log",
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_conv, use_container_width=True)

        st.markdown("#### Top-5 Kandidat S-Box Terbaik Hasil Simulasi ACO")
        top_rows = []
        for item in res["top"]:
            m = item["metrics"]
            top_rows.append({
                "Konstanta C": f"{item['c']} (0x{item['c']:02X})",
                "NL": f"{int(m['NL'])}",
                "SAC": f"{m['SAC']:.6f}",
                "BIC-NL": f"{m['BIC_NL']:.2f}",
                "BIC-SAC": f"{m['BIC_SAC']:.6f}",
                "LAP": f"{m['LAP']:.6f}",
                "DAP": f"{m['DAP']:.6f}",
                "Skor S": f"{m['S']:.7f}",
                "SV": f"{m['SV']:.6f}",
            })
        top_df = pd.DataFrame(top_rows, index=[item["name"] for item in res["top"]])
        st.markdown(render_bench_html(top_df, "ACO-1"), unsafe_allow_html=True)
