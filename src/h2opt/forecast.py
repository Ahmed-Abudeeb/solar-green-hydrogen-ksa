"""Day-ahead PV forecasting: persistence, smart persistence, LightGBM and LSTM.

Forecast set-up (honest, no look-ahead):
  * Issued at 00:00 local time for the 24 hours of day D.
  * Allowed information: everything observed up to the end of day D-1, plus
    quantities that are *deterministic* for day D (sun position, clear-sky
    envelope, calendar).
  * No numerical weather prediction (NWP) is used -- PVGIS gives no forecasts.
    Commercial day-ahead PV forecasts rely on NWP; the ML models here therefore
    learn "statistical" day-ahead skill (persistence of aerosol/dust regimes,
    seasonality). This is stated as a limitation in the README.

Split: train 2016-2021, validation 2022 (early stopping / model selection),
test 2023 (all reported numbers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TRAIN_YEARS, VAL_YEAR, TEST_YEAR

HOURS = np.arange(24)


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------
def to_daily_matrix(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """(n_days x 24) matrix of an hourly column, index = local date."""
    s = df[col]
    m = pd.DataFrame({"date": s.index.date, "hour": s.index.hour, "v": s.values})
    return m.pivot(index="date", columns="hour", values="v").sort_index()


def clear_sky_envelope(pv: pd.DataFrame, fit_years, window: int = 10, q: float = 0.97) -> pd.DataFrame:
    """Empirical clear-sky PV per (day-of-year, hour).

    For each day-of-year the q-quantile of PV across all training years within
    +/- `window` days. Using only training years avoids leakage. This is a
    data-driven alternative to a physical clear-sky model (Ineichen) + tracker
    model, and automatically includes the site's soiling/system losses.
    """
    idx = pd.to_datetime(pv.index)
    doy = np.minimum(idx.dayofyear.values, 365)
    fit = np.isin(idx.year, list(fit_years))
    vals, doys = pv.values[fit], doy[fit]
    env = np.zeros((366, 24))
    for d in range(1, 366):
        dist = np.abs(doys - d)
        dist = np.minimum(dist, 365 - dist)
        env[d] = np.quantile(vals[dist <= window], q, axis=0)
    env[0] = env[1]
    cs = pd.DataFrame(env[doy], index=pv.index, columns=pv.columns)
    return cs


def build_daily_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pv = to_daily_matrix(df, "pv_pu")
    cs = clear_sky_envelope(pv, TRAIN_YEARS)
    frames = {
        "pv": pv,
        "cs": cs,
        "elev": to_daily_matrix(df, "sun_elev"),
        "t2m": to_daily_matrix(df, "t2m"),
        "ws": to_daily_matrix(df, "ws10"),
        "gd": to_daily_matrix(df, "gd"),
        "poa": to_daily_matrix(df, "poa"),
    }
    return frames


def daily_clearness(fr) -> pd.Series:
    """Daily clear-sky index k_d = sum(PV)/sum(PV_clear)."""
    return (fr["pv"].sum(axis=1) / fr["cs"].sum(axis=1).clip(lower=1e-6)).clip(0, 1.2)


def tabular_features(fr) -> pd.DataFrame:
    """One row per (day D, hour h) with information available at 00:00 of D."""
    pv, cs = fr["pv"], fr["cs"]
    kd = daily_clearness(fr)
    diff_frac = (fr["gd"].sum(axis=1) / fr["poa"].sum(axis=1).clip(lower=1)).clip(0, 1)
    dates = pd.to_datetime(pv.index)
    day_feats = pd.DataFrame({
        "kd_1": kd.shift(1), "kd_2": kd.shift(2), "kd_3": kd.shift(3),
        "kd_7mean": kd.shift(1).rolling(7).mean(),
        "kd_7std": kd.shift(1).rolling(7).std(),
        "difffrac_1": diff_frac.shift(1),                # aerosol / dust proxy
        "difffrac_2": diff_frac.shift(2),
        "t2m_1": fr["t2m"].mean(axis=1).shift(1),
        "ws_1": fr["ws"].mean(axis=1).shift(1),
        "wsmax_1": fr["ws"].max(axis=1).shift(1),       # high wind -> dust uplift
        "dt2m_1": fr["t2m"].mean(axis=1).diff().shift(1),
        "doy_sin": np.sin(2 * np.pi * dates.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * dates.dayofyear / 365.25),
    }, index=pv.index)
    rows = []
    for h in HOURS:
        r = day_feats.copy()
        r["hour"] = h
        r["cs"] = cs[h]
        r["elev"] = fr["elev"][h]
        r["pv_1"] = pv[h].shift(1)
        r["pv_2"] = pv[h].shift(2)
        r["k_1"] = (pv[h].shift(1) / cs[h].shift(1).clip(lower=1e-3)).where(cs[h].shift(1) > 0.02, 0).clip(0, 1.3)
        r["target"] = pv[h]
        r["date"] = pv.index
        rows.append(r)
    X = pd.concat(rows).reset_index(drop=True)
    X["year"] = pd.to_datetime(X["date"]).dt.year
    return X.dropna()


FEATURES = ["hour", "cs", "elev", "pv_1", "pv_2", "k_1", "kd_1", "kd_2", "kd_3", "kd_7mean",
            "kd_7std", "difffrac_1", "difffrac_2", "t2m_1", "ws_1", "wsmax_1", "dt2m_1",
            "doy_sin", "doy_cos"]


def _to_matrix(X: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame({"date": X["date"].values, "hour": X["hour"].values, "v": pred})
    return out.pivot(index="date", columns="hour", values="v").sort_index()


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def forecast_persistence(fr) -> pd.DataFrame:
    """PV(D, h) = PV(D-1, h)."""
    return fr["pv"].shift(1)


def forecast_smart_persistence(fr) -> pd.DataFrame:
    """PV(D, h) = k_d(D-1) * PV_clear(D, h): persists the *clearness*, not the power,
    so it removes the seasonal day-to-day change in sun path."""
    kd = daily_clearness(fr).shift(1)
    return fr["cs"].mul(kd, axis=0)


def forecast_lgbm(fr, seed: int = 0, return_model: bool = False):
    import lightgbm as lgb
    X = tabular_features(fr)
    X = X[X["cs"] > 0.005]                      # daylight rows only; night forecast = 0
    tr, va = X[X.year.isin(TRAIN_YEARS)], X[X.year == VAL_YEAR]
    model = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=31,
                              min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
    model.fit(tr[FEATURES], tr["target"], eval_set=[(va[FEATURES], va["target"])],  # validation 2022 -> early stopping
              callbacks=[lgb.early_stopping(100, verbose=False)])
    pred = np.clip(model.predict(X[FEATURES]), 0, None)
    pred = np.minimum(pred, X["cs"].values * 1.05)
    fc = _to_matrix(X, pred).reindex(index=fr["pv"].index, columns=HOURS).fillna(0.0)
    fc[fr["pv"].shift(1).isna().any(axis=1)] = np.nan
    return (fc, model) if return_model else fc


def forecast_lstm(fr, seed: int = 0, lookback_days: int = 3, epochs: int = 60, verbose: bool = False):
    """Sequence-to-vector LSTM.

    Encoder: LSTM over the previous `lookback_days`*24 hourly observations
             [pv, clear-sky, clear-sky index, diffuse fraction, T2m, wind, hour sin/cos].
    Decoder: dense head that sees the LSTM state + the deterministic next-day
             clear-sky profile and day-of-year, and outputs the 24-h clear-sky
             index (sigmoid*1.2) which is multiplied by the clear-sky profile.
    Predicting the clear-sky *index* keeps the target stationary across seasons.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    pv, cs = fr["pv"], fr["cs"]
    dates = pd.to_datetime(pv.index)
    k = (pv / cs.clip(lower=1e-3)).where(cs > 0.02, 0).clip(0, 1.3)
    dfrac = (fr["gd"] / fr["poa"].clip(lower=1)).where(fr["poa"] > 5, 0)
    hs, hc = np.sin(2 * np.pi * HOURS / 24), np.cos(2 * np.pi * HOURS / 24)
    chans = [pv.values, cs.values, k.values, dfrac.values,
             (fr["t2m"].values - 27) / 10, (fr["ws"].values - 4) / 3,
             np.tile(hs, (len(pv), 1)), np.tile(hc, (len(pv), 1))]
    hourly = np.stack(chans, axis=-1).astype(np.float32)          # (days, 24, C)
    n_days, C = len(pv), hourly.shape[-1]
    L = lookback_days
    seq = np.stack([hourly[i - L:i].reshape(L * 24, C) if i >= L else np.zeros((L * 24, C), np.float32)
                    for i in range(n_days)])
    ctx = np.concatenate([cs.values, np.sin(2 * np.pi * dates.dayofyear.values / 365.25)[:, None],
                          np.cos(2 * np.pi * dates.dayofyear.values / 365.25)[:, None]], axis=1).astype(np.float32)
    y = pv.values.astype(np.float32)
    csv = cs.values.astype(np.float32)
    valid = np.arange(n_days) >= L
    years = dates.year.values
    tr = valid & np.isin(years, list(TRAIN_YEARS))
    va = valid & (years == VAL_YEAR)

    class Net(nn.Module):
        def __init__(self, hidden=64):
            super().__init__()
            self.lstm = nn.LSTM(C, hidden, num_layers=2, batch_first=True, dropout=0.2)
            self.head = nn.Sequential(nn.Linear(hidden + ctx.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(128, 24))

        def forward(self, s, c, csx):
            _, (h, _) = self.lstm(s)
            kk = torch.sigmoid(self.head(torch.cat([h[-1], c], dim=1))) * 1.2
            return kk * csx

    T = lambda a: torch.from_numpy(a)
    S, Cx, Y, CS = T(seq), T(ctx), T(y), T(csv)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    tr_idx, va_idx = np.where(tr)[0], np.where(va)[0]
    best, best_state, bad = np.inf, None, 0
    mask = lambda idx: (CS[idx] > 0.005).float()
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr_idx)
        for b in range(0, len(perm), 64):
            idx = perm[b:b + 64]
            out = net(S[idx], Cx[idx], CS[idx])
            m = mask(idx)
            loss = (((out - Y[idx]) ** 2) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            m = mask(va_idx)
            vl = ((((net(S[va_idx], Cx[va_idx], CS[va_idx]) - Y[va_idx]) ** 2) * m).sum() / m.sum()).item()
        sched.step(vl)
        if verbose:
            print(f"epoch {ep:3d} val RMSE {np.sqrt(vl):.4f}")
        if vl < best - 1e-6:
            best, best_state, bad = vl, {k_: v.clone() for k_, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 10:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(S, Cx, CS).numpy()
    fc = pd.DataFrame(pred, index=pv.index, columns=HOURS)
    fc[~valid] = np.nan
    return fc


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def metrics(actual: pd.DataFrame, fc: pd.DataFrame, cs: pd.DataFrame) -> dict:
    """Daylight-hour error metrics (night hours are trivially 0 and would flatter scores)."""
    a, f, c = actual.values.ravel(), fc.values.ravel(), cs.values.ravel()
    m = (c > 0.005) & ~np.isnan(f)
    e = f[m] - a[m]
    daily_a = actual.sum(axis=1)
    daily_f = fc.sum(axis=1)
    return {
        "RMSE (kW/kWp)": float(np.sqrt(np.mean(e ** 2))),
        "MAE (kW/kWp)": float(np.mean(np.abs(e))),
        "MBE (kW/kWp)": float(np.mean(e)),
        "nRMSE (% of mean daylight PV)": float(100 * np.sqrt(np.mean(e ** 2)) / np.mean(a[m])),
        "Daily energy MAPE (%)": float(100 * np.mean(np.abs(daily_f - daily_a) / daily_a)),
    }
