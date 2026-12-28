"""Descriptive indicators: yearly Moran's I, percentile ratio, concentration indices,
Kendall's W, Theil decomposition, beta-convergence, excess patients and COVID-period departure.
Usage: python 01_descriptive.py panel.csv neighbours.graph out_dir
"""
import sys, math, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

panel_csv, graph_file, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)

def read_W(path):
    lines = [l.split() for l in open(path) if l.strip()]
    n = int(lines[0][0]); W = np.zeros((n, n))
    for row in lines[1:]:
        i = int(row[0])
        for j in row[2:]:
            W[i - 1, int(j) - 1] = 1
    return W

W_MAT = read_W(graph_file)


def morans_i(vals, W=W_MAT, n_perm=999, seed=42):
    vals = np.asarray(vals, dtype=float)
    mask = np.isfinite(vals)
    if mask.sum() < 30:
        return np.nan, np.nan, np.nan, np.nan
    x = vals[mask]
    Wm = W[np.ix_(mask, mask)]
    rs = Wm.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    Wm = Wm / rs
    z = x - x.mean()
    denom = np.sum(z * z)
    if denom <= 1e-12:
        return 0.0, 1.0, 0.0, 0.0
    n = len(x)
    S0 = Wm.sum()
    I_obs = (n / S0) * (z @ Wm @ z) / denom
    rng = np.random.default_rng(seed)
    I_null = np.empty(n_perm)
    for b in range(n_perm):
        zp = rng.permutation(z)
        I_null[b] = (n / S0) * (zp @ Wm @ zp) / denom
    p_val = (np.sum(np.abs(I_null) >= abs(I_obs)) + 1.0) / (n_perm + 1.0)
    return float(I_obs), float(p_val), float(np.percentile(I_null, 2.5)), float(np.percentile(I_null, 97.5))

def kendall_w_null(mat, n_perm=1000, seed=42):
    """mat: (n_districts, n_years) matrix of metric (e.g., SIR or SR). Returns W_obs, null_mean, z_score, p_val."""
    valid_rows = np.all(np.isfinite(mat), axis=1)
    M = mat[valid_rows]
    n, k = M.shape
    if n < 20 or k < 3:
        return np.nan, np.nan, np.nan, np.nan
    def calc_W(X):
        R = np.column_stack([stats.rankdata(X[:, j]) for j in range(X.shape[1])])
        R_bar = R.sum(axis=1)
        S = np.sum((R_bar - R_bar.mean()) ** 2)
        return 12.0 * S / (k**2 * (n**3 - n))
    W_obs = calc_W(M)
    rng = np.random.default_rng(seed)
    W_null = np.empty(n_perm)
    for b in range(n_perm):
        Mp = np.column_stack([rng.permutation(M[:, j]) for j in range(k)])
        W_null[b] = calc_W(Mp)
    z = (W_obs - W_null.mean()) / (W_null.std() + 1e-12)
    p = (np.sum(W_null >= W_obs) + 1.0) / (n_perm + 1.0)
    return float(W_obs), float(W_null.mean()), float(z), float(p)

def calc_sii_rii_ci(y, rank_var, weights=None):
    """Compute Slope Index of Inequality (SII), Relative Index of Inequality (RII), and Concentration Index (C).
    rank_var: higher = more advantaged (e.g. university_graduate_share) or higher = more deprived (general_recipient_rate).
    """
    y = np.asarray(y, dtype=float)
    r = np.asarray(rank_var, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    m = np.isfinite(y) & np.isfinite(r) & np.isfinite(w) & (w > 0)
    if m.sum() < 30:
        return np.nan, np.nan, np.nan
    y, r, w = y[m], r[m], w[m]
    order = np.argsort(r)
    y, r, w = y[order], r[order], w[order]
    w_norm = w / w.sum()
    cum_w = np.cumsum(w_norm)
    ridit = cum_w - 0.5 * w_norm  # fractional socioeconomic rank in (0, 1)
    # Weighted OLS: y = a + b * ridit -> SII = b, RII = (a + b) / a (or exp(b) on log scale)
    W_diag = w_norm
    X = np.column_stack([np.ones_like(ridit), ridit])
    XtWX = (X.T * W_diag) @ X
    XtWy = (X.T * W_diag) @ y
    beta = np.linalg.lstsq(XtWX, XtWy, rcond=None)[0]
    a, b = beta[0], beta[1]
    sii = float(b)
    mu = float(np.sum(w_norm * y))
    rii = float((a + b) / a) if abs(a) > 1e-6 and (a > 0) and (a + b > 0) else np.nan
    # Concentration index C = (2 / mu) * cov_w(y, ridit)
    cov_yr = np.sum(w_norm * (y - mu) * (ridit - 0.5))
    ci = float(2.0 * cov_yr / mu) if abs(mu) > 1e-8 else np.nan
    return sii, rii, ci

def theil_decomp(y, groups, weights=None):
    """Theil-T inequality decomposition into Total, Between-Province, Within-Province, and Between-Share (%)."""
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    m = np.isfinite(y) & (y > 0) & np.isfinite(w) & (w > 0)
    y, g, w = y[m], g[m], w[m]
    w = w / w.sum()
    mu = np.sum(w * y)
    T_tot = float(np.sum(w * (y / mu) * np.log(y / mu)))
    T_btw = 0.0
    T_wth = 0.0
    for grp in np.unique(g):
        gm = (g == grp)
        wg = w[gm].sum()
        if wg <= 0: continue
        yg = y[gm]
        w_in = w[gm] / wg
        mug = np.sum(w_in * yg)
        share_g = wg * (mug / mu)
        T_btw += share_g * np.log(mug / mu)
        T_wth += share_g * np.sum(w_in * (yg / mug) * np.log(yg / mug))
    btw_pct = 100.0 * T_btw / T_tot if T_tot > 1e-12 else np.nan
    return float(T_tot), float(T_btw), float(T_wth), float(btw_pct)
df = pd.read_csv(panel_csv); df["metric"] = df["y_resp"] / df["E_offset"]
mode, tag = "COUNT", "CRC"; out_dir = out

# Module R2 & R5: Yearly Spatial Autocorrelation, Equity (SII/RII/CI), Theil Decomposition, Persistence
yrs = sorted(df["year"].unique())
yearly_metrics = []
for y in yrs:
    g = df[df["year"] == y].set_index("region_id").reindex(range(1, 230))
    m_vals = g["metric"].values
    I_val, I_p, I_lo, I_hi = morans_i(m_vals, n_perm=499, seed=100 + int(y))
    valid_m = m_vals[np.isfinite(m_vals) & (m_vals > 0)]
    p90 = np.percentile(valid_m, 90) if len(valid_m) > 10 else np.nan
    p10 = np.percentile(valid_m, 10) if len(valid_m) > 10 else np.nan
    p90_p10 = p90 / p10 if (pd.notna(p10) and p10 > 0) else np.nan

    sii_dep, rii_dep, ci_dep = calc_sii_rii_ci(g["metric"].values, g["general_recipient_rate"].values, g["population"].values)
    sii_edu, rii_edu, ci_edu = calc_sii_rii_ci(g["metric"].values, g["university_graduate_share"].values, g["population"].values)
    nat_lvl = float(df[df["year"] == y]["y_resp"].sum()) if mode == "COUNT" else float(df[df["year"] == y]["metric"].mean())
    yearly_metrics.append({
        "year": int(y), "nat_level": nat_lvl,
        "moran_I": I_val, "moran_p": I_p, "moran_null_lo": I_lo, "moran_null_hi": I_hi,
        "p90_p10": p90_p10, "sii_deprivation": sii_dep, "rii_deprivation": rii_dep, "ci_deprivation": ci_dep,
        "sii_education": sii_edu, "rii_education": rii_edu, "ci_education": ci_edu,
    })
yr_df = pd.DataFrame(yearly_metrics)
yr_df.to_csv(out_dir / f"R2_R5_Yearly_Inequality_Moran_{tag}.csv", index=False)

# Moran's I temporal trend
tau_m, p_m = stats.kendalltau(yr_df["year"], yr_df["moran_I"]) if len(yr_df) >= 4 else (np.nan, np.nan)

# Kendall's W persistence vs 1,000-rep null
piv = df.pivot(index="region_id", columns="year", values="metric")
W_obs, W_null, W_z, W_p = kendall_w_null(piv.values, n_perm=1000, seed=42)

# Pooled district-level Theil-T decomposition (Between vs Within Province) & Beta-Convergence
dist_pool = df.groupby(["region_id", "sido"]).agg(
    mean_metric=("metric", "mean"),
    total_y=("y_resp", "sum"),
    total_E=("E_offset", "sum"),
    mean_pop=("population", "mean"),
    mean_dep=("general_recipient_rate", "mean"),
    mean_edu=("university_graduate_share", "mean"),
).reset_index()
T_tot, T_btw, T_wth, T_btw_pct = theil_decomp(dist_pool["mean_metric"].values, dist_pool["sido"].values, dist_pool["mean_pop"].values)

# Beta-convergence: regress log(late/early) on log(early)
half = max(1, len(yrs) // 2)
early_y, late_y = yrs[:half], yrs[half:]
d_early = df[df["year"].isin(early_y)].groupby("region_id")["metric"].mean()
d_late  = df[df["year"].isin(late_y)].groupby("region_id")["metric"].mean()
conv_df = pd.concat([d_early.rename("e"), d_late.rename("l")], axis=1).dropna()
conv_df = conv_df[(conv_df["e"] > 0) & (conv_df["l"] > 0)]
if len(conv_df) > 30:
    sl_b, _, r_b, p_b, _ = stats.linregress(np.log(conv_df["e"]), np.log(conv_df["l"] / conv_df["e"]))
else:
    sl_b, p_b = np.nan, np.nan

# Module R3: Counterfactual Excess Burden (above P10 best-decile & above national SIR=1.0) + Kitagawa 3-Factor + COVID Break
if mode == "COUNT":
    dist_pool["pooled_sir"] = dist_pool["total_y"] / np.maximum(dist_pool["total_E"], 1e-6)
    p10_bench = np.percentile(dist_pool["pooled_sir"], 10)
    dist_pool["excess_p10"] = np.maximum(0.0, dist_pool["total_y"] - dist_pool["total_E"] * p10_bench)
    dist_pool["excess_nat"] = np.maximum(0.0, dist_pool["total_y"] - dist_pool["total_E"])
    total_events = float(dist_pool["total_y"].sum())
    excess_p10_total = float(dist_pool["excess_p10"].sum())
    excess_nat_total = float(dist_pool["excess_nat"].sum())
    excess_p10_pct = 100.0 * excess_p10_total / max(total_events, 1.0)
    excess_nat_pct = 100.0 * excess_nat_total / max(total_events, 1.0)
    # Kitagawa-style total change decomposition (first year vs last year): Population + Expected Structure + SIR Residual
    y0, y1 = yrs[0], yrs[-1]
    g0, g1 = df[df["year"] == y0], df[df["year"] == y1]
    c0, c1 = float(g0["y_resp"].sum()), float(g1["y_resp"].sum())
    pop0, pop1 = float(g0["population"].sum()), float(g1["population"].sum())
    cr0, cr1 = c0 / max(pop0, 1.0), c1 / max(pop1, 1.0)
    delta_total_pct = 100.0 * (c1 - c0) / max(c0, 1.0)
    pop_comp_pct = 100.0 * ((pop1 - pop0) * (cr0 + cr1) / 2.0) / max(c0, 1.0)
    rate_comp_pct = 100.0 * ((cr1 - cr0) * (pop0 + pop1) / 2.0) / max(c0, 1.0)
else:
    p10_bench = np.percentile(dist_pool["mean_metric"], 10)
    dist_pool["excess_p10"] = np.maximum(0.0, (dist_pool["mean_metric"] - p10_bench) * dist_pool["mean_pop"] / 100.0)
    dist_pool["excess_nat"] = np.maximum(0.0, (dist_pool["mean_metric"] - dist_pool["mean_metric"].median()) * dist_pool["mean_pop"] / 100.0)
    total_events = float((dist_pool["mean_metric"] * dist_pool["mean_pop"] / 100.0).sum())
    excess_p10_total = float(dist_pool["excess_p10"].sum())
    excess_nat_total = float(dist_pool["excess_nat"].sum())
    excess_p10_pct = 100.0 * excess_p10_total / max(total_events, 1.0)
    excess_nat_pct = 100.0 * excess_nat_total / max(total_events, 1.0)
    c0 = float(yr_df["nat_level"].iloc[0]); c1 = float(yr_df["nat_level"].iloc[-1])
    delta_total_pct = 100.0 * (c1 - c0) / max(c0, 1e-6)
    pop_comp_pct, rate_comp_pct = 0.0, delta_total_pct

# COVID-19 structural break & 2025-2027 damped forecast
pre_df = yr_df[yr_df["year"] <= 2019]
post_df = yr_df[yr_df["year"] >= 2020]
covid_break_pct = 0.0
cf_years, cf_vals = [], []
if len(pre_df) >= 4 and len(post_df) >= 2:
    sl_pre, ic_pre, _, _, _ = stats.linregress(pre_df["year"], pre_df["nat_level"])
    cf_years = post_df["year"].tolist()
    cf_vals = [float(ic_pre + sl_pre * y) for y in cf_years]
    obs_post = post_df["nat_level"].sum()
    cf_post = sum(cf_vals)
    covid_break_pct = float(100.0 * (obs_post - cf_post) / max(abs(cf_post), 1e-6))
# Damped 2025-2027 projection from recent 5 years
rec = yr_df.tail(min(6, len(yr_df)))
sl_r, ic_r, _, _, se_r = stats.linregress(rec["year"], rec["nat_level"]) if len(rec) >= 3 else (0.0, float(yr_df["nat_level"].iloc[-1]), 0, 1, 0)
last_y = int(yr_df["year"].iloc[-1])
last_v = float(yr_df["nat_level"].iloc[-1])
res_sd = float(np.std(rec["nat_level"] - (ic_r + sl_r * rec["year"]), ddof=1)) if len(rec) >= 3 else 0.05 * abs(last_v)
proj_years = [last_y + 1, last_y + 2, last_y + 3]
damps = [0.85, 0.72, 0.61]
proj_vals, proj_lo, proj_hi = [], [], []
cur = last_v
for h_i, dmp in enumerate(damps, 1):
    cur = cur + sl_r * dmp
    w = 1.96 * res_sd * math.sqrt(h_i)
    proj_vals.append(float(cur))
    proj_lo.append(float(max(0.0, cur - w)))
    proj_hi.append(float(cur + w))

# Module R7: Pareto / Lorenz Geographic Targeting Frontier
ex_sorted = np.sort(dist_pool["excess_nat"].values)[::-1]
tot_ex = ex_sorted.sum()
if tot_ex > 0:
    cum_ex = np.cumsum(ex_sorted) / tot_ex * 100.0
else:
    cum_ex = np.linspace(0, 100, len(ex_sorted))
cum_dist = np.arange(1, len(ex_sorted) + 1) / len(ex_sorted) * 100.0
top10_cap = float(cum_ex[min(22, len(cum_ex) - 1)])  # 23/229 = 10.0%
top20_cap = float(cum_ex[min(45, len(cum_ex) - 1)])  # 46/229 = 20.1%
# Gini of excess burden concentration across 229 districts
auc = np.trapz(np.concatenate([[0], cum_ex]) / 100.0, np.concatenate([[0], cum_dist]) / 100.0)
excess_gini = float(2.0 * auc - 1.0)


json.dump(dict(kendall_W=W_obs, theil_between_pct=T_btw_pct, beta_slope=sl_b, beta_p=p_b,
               excess_above_expected=excess_nat_total, covid_break_pct=covid_break_pct,
               top20_share=top20_cap, excess_gini=excess_gini), open(out / "summary.json", "w"), indent=2, default=float)

# National change and COVID-period departure from national totals over all districts (optional 4th argument: csv with year,c)
if len(sys.argv) > 4:
    nt = pd.read_csv(sys.argv[4]); pre = nt[nt.year <= 2019]; post = nt[nt.year >= 2020]
    fit = stats.linregress(pre.year, pre.c)
    print("change_pct", 100 * (nt.c.iloc[-1] / nt.c.iloc[0] - 1))
    print("covid_departure_pct", 100 * (post.c.sum() / (fit.intercept + fit.slope * post.year).sum() - 1))
