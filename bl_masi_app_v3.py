"""
bl_masi_app_v3.py — Black-Litterman Portfolio Optimization Engine (v3)
Formulas: Ernstsson & Börjes Liljesvan (KTH, 2021)
  • Eq. 2.8  : δ = (E(r_M) - r_f) / σ²_M
  • Eq. 2.11 : Π = δ Σ w_M
  • Eq. 2.13 : μ* = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹Π + PᵀΩ⁻¹q]
  • Eq. 2.14 : μ* = Π + τΣPᵀ(Ω + τPΣPᵀ)⁻¹(q − PΠ)   [cross-check]
  • Optimal  : w* = (δΣ)⁻¹ μ*  (normalized, long-only)
"""

import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from scipy.optimize import minimize
from scipy.stats import norm

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Black-Litterman MASI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
.metric-card { background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:16px; text-align:center; }
.section-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem; font-weight: 600; color: #64748b;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-bottom: 0.5rem; border-bottom: 1px solid #1e293b; padding-bottom: 0.3rem;
}
.stMetric label { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #64748b; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — DATA
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_prices(file) -> pd.DataFrame:
    df = pd.read_csv(file, sep=';')
    df.columns = df.columns.str.strip()
    if "Date" not in df.columns:
        raise ValueError("Colonne 'Date' absente du CSV.")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in df.columns.difference(["Date"]):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["Date"]).sort_values("Date").set_index("Date").ffill()


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def annualized_cov(returns: pd.DataFrame, freq: int) -> np.ndarray:
    return returns.cov().values * freq


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — BLACK-LITTERMAN CORE  (KTH Eq. 2.8, 2.11, 2.13, 2.14)
# ══════════════════════════════════════════════════════════════════════════════

def normalize(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if s > 0 else np.ones_like(w) / len(w)


def compute_delta(mu_M: float, rf: float, sigma_M_input: float) -> tuple:
    """
    Eq. 2.8 — δ = (E(r_M) - r_f) / σ²_M
    Uses user-supplied market volatility (σ_M) directly.
    """
    sigma2_M = sigma_M_input ** 2
    if sigma2_M <= 0:
        raise ValueError("σ²_M ≤ 0 — vérifiez la volatilité MASI.")
    delta = (mu_M - rf) / sigma2_M
    return delta, sigma2_M


def implied_returns(delta: float, Sigma: np.ndarray, w_M: np.ndarray) -> np.ndarray:
    """Eq. 2.11 — Π = δ Σ w_M"""
    return delta * Sigma @ normalize(w_M)


def build_views(
    absolute_views: list,
    relative_views: list,
    assets: list,
    Sigma: np.ndarray,
    tau: float,
) -> tuple:
    """Build P (K×N), q (K,), Omega (K×K) from view definitions."""
    n = len(assets)
    all_views = absolute_views + relative_views
    K = len(all_views)

    P = np.zeros((K, n))
    q = np.zeros(K)
    confidences = np.zeros(K)

    for idx, v in enumerate(absolute_views):
        j = assets.index(v["asset"])
        P[idx, j] = 1.0
        q[idx] = v["return"]
        confidences[idx] = v["confidence"]

    for i, v in enumerate(relative_views):
        idx = i + len(absolute_views)
        P[idx, assets.index(v["asset_long"])] = 1.0
        P[idx, assets.index(v["asset_short"])] = -1.0
        q[idx] = v["return"]
        confidences[idx] = v["confidence"]

    # He & Litterman Ω calibration: Ω_ii = ((1-c)/c) · τ·(PΣPᵀ)_ii
    base_var = np.diag(tau * P @ Sigma @ P.T)
    scaling = (1.0 - confidences) / np.maximum(confidences, 1e-8)
    Omega = np.diag(np.maximum(scaling * base_var, 1e-12))
    return P, q, Omega


def bl_posterior(
    Sigma: np.ndarray, Pi: np.ndarray,
    P: np.ndarray, q: np.ndarray,
    Omega: np.ndarray, tau: float
) -> tuple:
    """Eq. 2.13 — μ* and Σ* with Eq. 2.14 cross-check."""
    tauS_inv = np.linalg.inv(tau * Sigma)
    Omega_inv = np.linalg.inv(Omega)
    M_inv = np.linalg.inv(tauS_inv + P.T @ Omega_inv @ P)
    mu_star = M_inv @ (tauS_inv @ Pi + P.T @ Omega_inv @ q)
    # Eq. 2.14 cross-check
    mu_alt = Pi + tau * Sigma @ P.T @ np.linalg.inv(Omega + tau * P @ Sigma @ P.T) @ (q - P @ Pi)
    if not np.allclose(mu_star, mu_alt, atol=1e-7):
        st.warning("Discordance Eq. 2.13 / 2.14 — vérifiez les inputs.")
    return mu_star, M_inv


def optimal_weights(delta: float, Sigma: np.ndarray, mu_star: np.ndarray) -> np.ndarray:
    """w* = (δΣ)⁻¹ μ*, long-only, normalized."""
    raw = np.linalg.inv(delta * Sigma) @ mu_star
    raw = np.maximum(raw, 0.0)
    return normalize(raw)


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 3 — ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════

def port_stats(w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray, rf: float) -> dict:
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ Sigma @ w))
    return {"return": ret, "volatility": vol,
            "sharpe": (ret - rf) / vol if vol > 0 else np.nan}


def compute_var_cvar(
    w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray,
    confidence: float, horizon_days: int
) -> dict:
    """Parametric VaR & CVaR over a given horizon."""
    p_mu = float(w @ mu) * (horizon_days / 252)
    p_vol = float(np.sqrt(w @ Sigma @ w)) * np.sqrt(horizon_days / 252)
    z = norm.ppf(1 - confidence)
    var = -(p_mu + z * p_vol)
    cvar = -(p_mu - p_vol * norm.pdf(norm.ppf(1 - confidence)) / (1 - confidence))
    return {"VaR": var, "CVaR": cvar}


def risk_ratios(
    w: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
    rf: float,
    returns_df: pd.DataFrame,
    sigma_M: float,
    mu_M: float,
    betas_input: np.ndarray,
) -> dict:
    """
    Compute Sharpe, Treynor, Sortino, Jensen Alpha, VaR, CVaR.

    Portfolio beta = sum(w_i * beta_i) using user-supplied per-asset betas.
    Market risk premium uses user-supplied σ_M and μ_M.
    """
    hist = returns_df.values @ w          # historical portfolio returns (periodic)
    p_ret = float(w @ mu)                 # annualised posterior expected return
    p_vol = float(np.sqrt(w @ Sigma @ w)) # annualised posterior volatility

    # ── Portfolio beta (weighted sum of user-supplied asset betas) ────────
    portfolio_beta = float(w @ betas_input)

    # ── Sharpe ────────────────────────────────────────────────────────────
    sharpe = (p_ret - rf) / p_vol if p_vol > 0 else np.nan

    # ── Treynor ───────────────────────────────────────────────────────────
    # Treynor = (E[r_p] - r_f) / β_p
    treynor = (p_ret - rf) / portfolio_beta if portfolio_beta != 0 else np.nan

    # ── Sortino ───────────────────────────────────────────────────────────
    # Downside deviation uses only negative periodic returns, annualised
    freq = returns_df.shape[0]            # rough proxy; divide-by-sqrt for annualisation
    # Use the actual annualisation factor from the periodic series length
    # (caller already annualised Sigma by freq; use same factor here)
    annualisation = np.sqrt(
        252 if freq > 200 else 52 if freq > 50 else 12
    )
    down = hist[hist < 0]
    d_vol_annual = np.std(down) * annualisation if len(down) > 1 else np.nan
    sortino = (p_ret - rf) / d_vol_annual if (d_vol_annual and d_vol_annual > 0) else np.nan

    # ── Jensen Alpha ──────────────────────────────────────────────────────
    # α = E[r_p] - [r_f + β_p · (E[r_M] - r_f)]
    jensen_alpha = p_ret - (rf + portfolio_beta * (mu_M - rf))

    return {
        "Sharpe Ratio":    sharpe,
        "Treynor Ratio":   treynor,
        "Sortino Ratio":   sortino,
        "Alpha de Jensen": jensen_alpha,
        "Beta Portefeuille": portfolio_beta,
    }


def efficient_frontier(mu: np.ndarray, Sigma: np.ndarray, rf: float, n_pts: int = 150) -> pd.DataFrame:
    n = len(mu)
    rows = []
    for target in np.linspace(mu.min() * 0.5, mu.max() * 1.5, n_pts):
        res = minimize(
            lambda w: w @ Sigma @ w,
            np.ones(n) / n,
            method="SLSQP",
            bounds=[(0, 1)] * n,
            constraints=[
                {"type": "eq", "fun": lambda w: w.sum() - 1},
                {"type": "eq", "fun": lambda w, t=target: w @ mu - t},
            ],
            options={"ftol": 1e-10, "maxiter": 1000},
        )
        if res.success:
            vol = np.sqrt(res.fun)
            rows.append({"Return": target, "Volatility": vol,
                         "Sharpe": (target - rf) / vol if vol > 0 else 0})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — INPUTS
# ══════════════════════════════════════════════════════════════════════════════

st.title("Black-Litterman · Allocation MASI")

with st.sidebar:
    st.header("Configuration")

    # ── 1. Data ──────────────────────────────────────────────
    st.subheader("1. Données de Prix")
    uploaded = st.file_uploader("CSV  (colonne 'Date' + prix)", type=["csv"])
    freq = st.selectbox("Fréquence", ["Quotidien (252)", "Hebdomadaire (52)", "Mensuel (12)"])
    freq = {"Quotidien (252)": 252, "Hebdomadaire (52)": 52, "Mensuel (12)": 12}[freq]

    # ── 2. Market parameters ─────────────────────────────────
    st.subheader("2. Paramètres de Marché")
    market_return = st.number_input("Rendement MASI attendu (%)", value=10.0, step=0.5) / 100
    rf = st.number_input("Taux sans risque (%)", value=3.0, step=0.1) / 100
    sigma_M_pct = st.number_input(
        "Volatilité du MASI (%)",
        value=12.0, min_value=0.1, max_value=100.0, step=0.5,
        help="Volatilité annualisée du marché MASI. Utilisée pour δ = (E(r_M)−r_f)/σ²_M "
             "et pour les métriques Treynor/Jensen."
    )
    sigma_M = sigma_M_pct / 100   # decimal form
    tau = st.number_input("τ (confiance dans le prior)", value=0.05,
                          min_value=0.001, max_value=1.0, step=0.01)

    # ── 3. VaR ───────────────────────────────────────────────
    st.subheader("3. Paramètres VaR")
    var_conf = st.slider("Niveau de confiance VaR (%)", 90, 99, 95) / 100
    var_horizon = st.number_input("Horizon VaR (jours)", value=1, min_value=1, max_value=252)

# ──────────────────────────────────────────────────────────────
# EARLY EXIT
# ──────────────────────────────────────────────────────────────
if uploaded is None:
    st.info("Chargez un fichier CSV dans la barre latérale pour démarrer.")
    st.stop()

try:
    prices = load_prices(uploaded)
except Exception as exc:
    st.error(f"Erreur de lecture CSV : {exc}")
    st.stop()

assets = list(prices.columns)
n = len(assets)

if n < 2:
    st.error("Le fichier doit contenir au moins 2 actifs.")
    st.stop()

returns = log_returns(prices)
Sigma = annualized_cov(returns, freq)

# ── 4. MASI weights ──────────────────────────────────────────
with st.sidebar:
    st.subheader("4. Poids MASI (dans l'indice global)")
    st.caption(
        "Entrez le poids réel de chaque actif dans le MASI complet. "
        "La normalisation (Σ=1) est appliquée automatiquement."
    )
    default_w = round(1 / 77, 4)
    w_M_raw = np.array([
        st.number_input(f"w_MASI · {a}", min_value=0.0, max_value=1.0,
                        value=default_w, step=0.001, format="%.4f", key=f"wm_{a}")
        for a in assets
    ])
    total_wM = w_M_raw.sum()
    st.metric("Somme poids saisis", f"{total_wM:.4f}")
    if total_wM > 1.001:
        st.warning(f"Somme ({total_wM:.4f}) > 1 — les poids seront normalisés.")

# ── 5. Beta par actif ─────────────────────────────────────────
with st.sidebar:
    st.subheader("5. Bêta des Actifs (vs MASI)")
    st.caption(
        "Bêta de chaque actif par rapport au MASI. "
        "Le bêta du portefeuille = Σ(w_i · β_i)."
    )
    betas_input = np.array([
        st.number_input(
            f"β · {a}", min_value=-5.0, max_value=5.0,
            value=1.0, step=0.05, format="%.2f", key=f"beta_{a}"
        )
        for a in assets
    ])

w_M_norm = normalize(w_M_raw)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION — INVESTOR VIEWS
# ══════════════════════════════════════════════════════════════════════════════

st.header("Vues des Investisseurs")
col_abs, col_rel = st.columns(2)

absolute_views: list = []
relative_views: list = []

with col_abs:
    st.markdown('<div class="section-title">Vues Absolues — Rendement Attendu</div>',
                unsafe_allow_html=True)
    n_abs = int(st.number_input("Nombre de vues absolues", 0, n, 0, key="n_abs"))
    for i in range(n_abs):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            asset_sel = st.selectbox(f"Actif {i+1}", assets, key=f"abs_asset_{i}")
        with c2:
            exp_ret_pct = st.number_input(
                "Rendement attendu (%)", value=8.0, step=0.5, key=f"abs_ret_{i}",
                help="Rendement annualisé attendu pour cet actif"
            )
        with c3:
            conf = st.slider("Confiance", 0.01, 1.0, 0.5, 0.01, key=f"abs_conf_{i}")
        absolute_views.append({
            "asset": asset_sel,
            "return": exp_ret_pct / 100,
            "confidence": conf,
        })

with col_rel:
    st.markdown('<div class="section-title">Vues Relatives — Surperformance</div>',
                unsafe_allow_html=True)
    n_rel = int(st.number_input("Nombre de vues relatives", 0, max(n - 1, 0), 0, key="n_rel"))
    for i in range(n_rel):
        c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
        with c1:
            asset_a = st.selectbox(f"Long {i+1}", assets, key=f"rel_a_{i}")
        with c2:
            asset_b = st.selectbox(
                f"Short {i+1}", [a for a in assets if a != asset_a], key=f"rel_b_{i}"
            )
        with c3:
            outperf = st.number_input(
                "Surperformance (%)", value=5.0, step=0.5, key=f"rel_ret_{i}",
                help="Écart de rendement attendu (Long − Short), annualisé"
            ) / 100
        with c4:
            conf_r = st.slider("Confiance", 0.01, 1.0, 0.5, 0.01, key=f"rel_conf_{i}")
        relative_views.append({
            "asset_long": asset_a,
            "asset_short": asset_b,
            "return": outperf,
            "confidence": conf_r,
        })

# ══════════════════════════════════════════════════════════════════════════════
# CORE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

all_views = absolute_views + relative_views
has_views = len(all_views) > 0

# δ now uses user-supplied σ_M (Eq. 2.8)
delta, sigma2_M = compute_delta(market_return, rf, sigma_M)
Pi = implied_returns(delta, Sigma, w_M_raw)

if has_views:
    P, q_vec, Omega = build_views(absolute_views, relative_views, assets, Sigma, tau)
    try:
        mu_star, Sigma_star = bl_posterior(Sigma, Pi, P, q_vec, Omega, tau)
    except np.linalg.LinAlgError as exc:
        st.error(f"Erreur algèbre linéaire : {exc}")
        st.stop()
else:
    mu_star = Pi.copy()
    Sigma_star = tau * Sigma

# Guard against extreme/aberrant posterior returns (clip to ±100%)
mu_star = np.clip(mu_star, -1.0, 1.0)

w_star = optimal_weights(delta, Sigma, mu_star)
stats_bl = port_stats(w_star, mu_star, Sigma, rf)
var_res = compute_var_cvar(w_star, mu_star, Sigma, var_conf, int(var_horizon))
ratios = risk_ratios(
    w_star, mu_star, Sigma, rf, returns,
    sigma_M=sigma_M, mu_M=market_return, betas_input=betas_input
)

# Reference portfolios
stats_mkt = port_stats(w_M_norm, Pi, Sigma, rf)
stats_eq  = port_stats(np.ones(n) / n, Pi, Sigma, rf)

# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD — HEADER METRICS
# ══════════════════════════════════════════════════════════════════════════════

st.header("Résultats")
m1, m2, m3, m4, m5, m6 = st.columns(6)

def _delta(val, ref):
    d = val - ref
    return f"{d:+.2f}" if not (np.isnan(d) or np.isinf(d)) else None

m1.metric("δ (Aversion risque)", f"{delta:.4f}")
m2.metric("Rendement BL", f"{stats_bl['return']*100:.2f}%",
          delta=_delta(stats_bl['return']*100, stats_eq['return']*100))
m3.metric("Volatilité BL", f"{stats_bl['volatility']*100:.2f}%",
          delta=_delta(stats_bl['volatility']*100, stats_eq['volatility']*100))
m4.metric("Sharpe BL", f"{stats_bl['sharpe']:.4f}",
          delta=_delta(stats_bl['sharpe'], stats_eq['sharpe']))
m5.metric(f"VaR {int(var_conf*100)}% ({int(var_horizon)}j)",
          f"{var_res['VaR']*100:.2f}%")
m6.metric("CVaR (ES)", f"{var_res['CVaR']*100:.2f}%")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Poids Optimaux",
    "Rendements & Prior",
    "Graphiques Prix",
    "Frontière Efficiente",
    "Ratios de Risque",
])

# ── TAB 1 — OPTIMAL WEIGHTS ───────────────────────────────────────────────────
with tab1:
    col_l, col_r = st.columns([1, 1])

    with col_l:
        wt_df = pd.DataFrame({
            "Actif": assets,
            "Poids BL (%)": (w_star * 100).round(4),
            "Poids MASI norm. (%)": (w_M_norm * 100).round(4),
            "Δ vs MASI norm. (pp)": ((w_star - w_M_norm) * 100).round(4),
            "Prior Π (%)": (Pi * 100).round(4),
            "Posterior μ* (%)": (mu_star * 100).round(4),
        }).sort_values("Poids BL (%)", ascending=False)

        def _color_delta(val):
            if val > 0:   return "color: #4ade80"
            elif val < 0: return "color: #f87171"
            return ""

        st.markdown('<div class="section-title">Allocation Optimale</div>', unsafe_allow_html=True)
        st.dataframe(
            wt_df.style.map(_color_delta, subset=["Δ vs MASI norm. (pp)"]).format({
                c: "{:.4f}" for c in wt_df.columns if c != "Actif"
            }).format({"Δ vs MASI norm. (pp)": "{:+.4f}"}),
            use_container_width=True, hide_index=True,
        )
        buf = io.StringIO()
        wt_df.to_csv(buf, index=False)
        st.download_button("Télécharger (CSV)", buf.getvalue(), "bl_weights.csv", "text/csv")

    with col_r:
        fig_w = go.Figure()
        fig_w.add_trace(go.Bar(name="Poids BL", x=assets, y=w_star * 100,
                               marker_color="#3b82f6"))
        fig_w.add_trace(go.Bar(name="MASI normalisé", x=assets, y=w_M_norm * 100,
                               marker_color="#64748b", opacity=0.7))
        fig_w.update_layout(barmode="group", title="Poids BL vs MASI normalisé (%)",
                            yaxis_title="%", xaxis_tickangle=-30, height=360,
                            legend=dict(orientation="h", y=-0.25),
                            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_w, use_container_width=True)

        fig_pie = go.Figure(go.Pie(
            labels=assets, values=w_star * 100, hole=0.4, textinfo="label+percent"))
        fig_pie.update_layout(title="Répartition BL", height=300, showlegend=False,
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pie, use_container_width=True)

# ── TAB 2 — RETURNS & PRIOR ───────────────────────────────────────────────────
with tab2:
    col_l2, col_r2 = st.columns([1, 1])

    with col_l2:
        K = len(all_views)
        info_df = pd.DataFrame({
            "Paramètre": ["E(r_M) MASI", "r_f", "σ_M (input)", "σ²_M", "δ", "τ",
                          "N actifs", "K vues", "Σ poids MASI bruts", "Observations"],
            "Valeur": [
                f"{market_return*100:.2f}%", f"{rf*100:.2f}%",
                f"{sigma_M*100:.2f}%", f"{sigma2_M*100:.4f}%",
                f"{delta:.6f}", f"{tau}",
                str(n), str(K), f"{w_M_raw.sum():.4f}",
                f"{len(returns)} périodes",
            ],
        })
        st.markdown('<div class="section-title">Paramètres du Modèle</div>', unsafe_allow_html=True)
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    with col_r2:
        fig_ret = go.Figure()
        fig_ret.add_trace(go.Bar(name="Prior Π", x=assets, y=Pi * 100,
                                 marker_color="#8b5cf6"))
        fig_ret.add_trace(go.Bar(name="Posterior μ*", x=assets, y=mu_star * 100,
                                 marker_color="#3b82f6"))
        fig_ret.update_layout(barmode="group", title="Rendements Π vs μ* (%)",
                              yaxis_title="%", xaxis_tickangle=-30, height=380,
                              legend=dict(orientation="h", y=-0.25),
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_ret, use_container_width=True)

        cov_df = pd.DataFrame(Sigma * 100, index=assets, columns=assets)
        fig_hm = px.imshow(cov_df, text_auto=".3f", color_continuous_scale="RdBu_r",
                           title="Matrice Σ annualisée (%)")
        fig_hm.update_layout(height=320, plot_bgcolor="rgba(0,0,0,0)",
                             paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hm, use_container_width=True)

# ── TAB 3 — HISTORICAL PRICES ─────────────────────────────────────────────────
with tab3:
    norm_p = prices / prices.iloc[0] * 100
    fig_pr = go.Figure()
    for col in norm_p.columns:
        fig_pr.add_trace(go.Scatter(x=norm_p.index, y=norm_p[col], name=col, mode="lines"))
    fig_pr.add_hline(y=100, line_dash="dot", line_color="#475569", opacity=0.5)
    fig_pr.update_layout(title="Prix Historiques (base 100)", yaxis_title="Indice",
                         xaxis_title="Date", height=450,
                         legend=dict(orientation="h", y=-0.2), hovermode="x unified",
                         plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_pr, use_container_width=True)

    rv = returns.rolling(30).std() * np.sqrt(freq) * 100
    fig_rv = go.Figure()
    for col in rv.columns:
        fig_rv.add_trace(go.Scatter(x=rv.index, y=rv[col], name=col, mode="lines", opacity=0.75))
    fig_rv.update_layout(title="Volatilité Glissante 30 Périodes (%)", yaxis_title="Volatilité (%)",
                         height=320, legend=dict(orientation="h", y=-0.25), hovermode="x unified",
                         plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_rv, use_container_width=True)

# ── TAB 4 — EFFICIENT FRONTIER ────────────────────────────────────────────────
with tab4:
    with st.spinner("Calcul de la frontière efficiente…"):
        ef_df = efficient_frontier(mu_star, Sigma, rf)

    if not ef_df.empty:
        fig_ef = go.Figure()
        fig_ef.add_trace(go.Scatter(
            x=ef_df["Volatility"] * 100, y=ef_df["Return"] * 100,
            mode="lines", name="Frontière Efficiente",
            line=dict(color="#3b82f6", width=2),
        ))
        fig_ef.add_trace(go.Scatter(
            x=[stats_bl["volatility"] * 100], y=[stats_bl["return"] * 100],
            mode="markers+text", name=f"BL (Sharpe={stats_bl['sharpe']:.3f})",
            marker=dict(symbol="star", size=18, color="#f59e0b"),
            text=["BL"], textposition="top right",
        ))
        fig_ef.add_trace(go.Scatter(
            x=[stats_mkt["volatility"] * 100], y=[stats_mkt["return"] * 100],
            mode="markers+text", name=f"MASI norm. (Sharpe={stats_mkt['sharpe']:.3f})",
            marker=dict(symbol="circle", size=12, color="#10b981"),
            text=["MASI"], textposition="top right",
        ))
        # CML
        cml_x = np.linspace(0, ef_df["Volatility"].max() * 100 * 1.1, 100)
        fig_ef.add_trace(go.Scatter(
            x=cml_x, y=rf * 100 + stats_bl["sharpe"] * cml_x,
            mode="lines", name="CML (BL)",
            line=dict(color="#f59e0b", dash="dash", width=1),
        ))
        for i, a in enumerate(assets):
            fig_ef.add_trace(go.Scatter(
                x=[np.sqrt(Sigma[i, i]) * 100], y=[mu_star[i] * 100],
                mode="markers+text", name=a,
                marker=dict(size=8, symbol="diamond"),
                text=[a], textposition="top right",
            ))
        fig_ef.update_layout(
            title="Frontière Efficiente BL", xaxis_title="Volatilité (%)",
            yaxis_title="Rendement (%)", height=520,
            legend=dict(orientation="h", y=-0.25), hovermode="closest",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_ef, use_container_width=True)

        comp_df = pd.DataFrame({
            "Portefeuille": ["Black-Litterman", "MASI normalisé", "Équipondéré"],
            "Rendement (%)": [f"{s['return']*100:.4f}" for s in (stats_bl, stats_mkt, stats_eq)],
            "Volatilité (%)": [f"{s['volatility']*100:.4f}" for s in (stats_bl, stats_mkt, stats_eq)],
            "Sharpe": [f"{s['sharpe']:.6f}" for s in (stats_bl, stats_mkt, stats_eq)],
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

# ── TAB 5 — RISK RATIOS ───────────────────────────────────────────────────────
with tab5:
    col_r1, col_r2 = st.columns([1, 1])

    with col_r1:
        st.markdown('<div class="section-title">Métriques de Performance</div>',
                    unsafe_allow_html=True)

        # Only the 5 required ratios + portfolio beta
        display_ratios = {
            "Sharpe Ratio":      ratios["Sharpe Ratio"],
            "Treynor Ratio":     ratios["Treynor Ratio"],
            "Sortino Ratio":     ratios["Sortino Ratio"],
            "Alpha de Jensen":   ratios["Alpha de Jensen"],
            "Bêta Portefeuille": ratios["Beta Portefeuille"],
        }
        ratio_df = pd.DataFrame({
            "Indicateur": list(display_ratios.keys()),
            "Valeur": [
                f"{v*100:.4f}%" if k == "Alpha de Jensen" else f"{v:.6f}"
                for k, v in display_ratios.items()
            ],
        })
        st.dataframe(ratio_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-title">Value at Risk</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Mesure": [
                f"VaR ({int(var_conf*100)}%, {int(var_horizon)}j)",
                f"CVaR ({int(var_conf*100)}%, {int(var_horizon)}j)",
            ],
            "Valeur": [
                f"{var_res['VaR']*100:.4f}%",
                f"{var_res['CVaR']*100:.4f}%",
            ],
        }), use_container_width=True, hide_index=True)

    with col_r2:
        radar_keys = ["Sharpe Ratio", "Treynor Ratio", "Sortino Ratio", "Alpha de Jensen"]
        radar_vals = [
            min(max(ratios.get(k, 0) if not np.isnan(ratios.get(k, 0)) else 0, -5), 10)
            for k in radar_keys
        ]
        fig_radar = go.Figure(go.Scatterpolar(
            r=radar_vals + [radar_vals[0]],
            theta=radar_keys + [radar_keys[0]],
            fill="toself",
            fillcolor="rgba(59,130,246,0.2)",
            line=dict(color="#3b82f6"),
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            title="Profil Risque-Performance", height=400,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

st.divider()
