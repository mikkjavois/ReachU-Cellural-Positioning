from __future__ import annotations

import argparse
import io
import math
from pathlib import Path
import urllib.request

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier


EARTH_RADIUS_M = 6_371_000.0
MERCATOR_R = 6_378_137.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300 DPI single-panel poster figures with keyless map tiles."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/data-labeled.csv"),
        help="Path to labeled CSV (default: data/data-labeled.csv).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("figures/poster"),
        help="Output folder for PNGs (default: figures/poster).",
    )
    parser.add_argument(
        "--step-start",
        type=int,
        default=1234,
        help="Start step for the zoomed sector-arc map (default: 1234).",
    )
    parser.add_argument(
        "--step-end",
        type=int,
        default=1270,
        help="End step for the zoomed sector-arc map (default: 1270).",
    )
    parser.add_argument(
        "--corridor-window",
        type=int,
        default=450,
        help="Window size (rows) for the corridor Before/After map (default: 450).",
    )
    parser.add_argument(
        "--tiles",
        choices=["esri_gray", "osm", "none"],
        default="esri_gray",
        help="Keyless map tile provider: 'esri_gray' (default), 'osm', or 'none'.",
    )
    parser.add_argument(
        "--true-km",
        type=float,
        default=None,
        help="Optional ground-truth route length (km) for the 3rd bar in the distance chart.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Export DPI (default: 300).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Geodesic and Web Mercator Math
# ---------------------------------------------------------------------------


def haversine_m(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def path_length_km(lat: np.ndarray, lon: np.ndarray) -> float:
    if len(lat) < 2:
        return 0.0
    return float(np.sum(haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])) / 1000.0)


def destination_point(
    lat_deg: float, lon_deg: float, bearing_deg: np.ndarray, distance_m: float
) -> tuple[np.ndarray, np.ndarray]:
    phi1 = np.radians(lat_deg)
    lam1 = np.radians(lon_deg)
    theta = np.radians(bearing_deg)
    delta = distance_m / EARTH_RADIUS_M

    sin_phi2 = np.sin(phi1) * np.cos(delta) + np.cos(phi1) * np.sin(delta) * np.cos(theta)
    phi2 = np.arcsin(np.clip(sin_phi2, -1.0, 1.0))
    lam2 = lam1 + np.arctan2(
        np.sin(theta) * np.sin(delta) * np.cos(phi1),
        np.cos(delta) - np.sin(phi1) * np.sin(phi2),
    )
    return np.degrees(phi2), np.degrees(lam2)


def build_sector_polygon_lonlat(
    lat: float,
    lon: float,
    radius_m: float,
    start_angle: float,
    end_angle: float,
    n_arc: int = 72,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute geodesic sector wedge coordinates, handling 0°/360° North wraparound."""
    s_ang = float(start_angle) % 360.0
    e_ang = float(end_angle) % 360.0

    if np.isclose(s_ang, e_ang) or abs(float(end_angle) - float(start_angle)) >= 360.0:
        bearings = np.linspace(0.0, 360.0, n_arc + 1)
        arc_lat, arc_lon = destination_point(lat, lon, bearings, radius_m)
        return arc_lon, arc_lat

    if s_ang < e_ang:
        bearings = np.linspace(s_ang, e_ang, n_arc)
    else:
        bearings = np.linspace(s_ang, e_ang + 360.0, n_arc) % 360.0

    arc_lat, arc_lon = destination_point(lat, lon, bearings, radius_m)
    poly_lon = np.concatenate(([lon], arc_lon, [lon]))
    poly_lat = np.concatenate(([lat], arc_lat, [lat]))
    return poly_lon, poly_lat


def lonlat_to_mercator(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = MERCATOR_R * np.radians(lon)
    lat_c = np.clip(lat, -85.05112878, 85.05112878)
    y = MERCATOR_R * np.log(np.tan(np.pi / 4.0 + np.radians(lat_c) / 2.0))
    return x, y


def mercator_to_lon(x: float) -> float:
    return float(np.degrees(x / MERCATOR_R))


def mercator_to_lat(y: float) -> float:
    return float(np.degrees(2.0 * np.arctan(np.exp(y / MERCATOR_R)) - np.pi / 2.0))


# ---------------------------------------------------------------------------
# Keyless Web Mercator Map Tile Stitcher
# ---------------------------------------------------------------------------


def _mercator_to_tile_xy(x: float, y: float, z: int) -> tuple[float, float]:
    n = 2**z
    lon = np.degrees(x / MERCATOR_R)
    lat = np.degrees(2.0 * np.arctan(np.exp(y / MERCATOR_R)) - np.pi / 2.0)
    xtile = (lon + 180.0) / 360.0 * n
    lat_rad = np.radians(lat)
    ytile = (1.0 - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / np.pi) / 2.0 * n
    return float(xtile), float(ytile)


def _tile_xy_to_mercator(xtile: float, ytile: float, z: int) -> tuple[float, float]:
    n = 2**z
    lon = xtile / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * ytile / n))))
    x = MERCATOR_R * np.radians(lon)
    y = MERCATOR_R * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return float(x), float(y)


def _fetch_tile_image(url: str) -> Image.Image | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TrajectoryPosterResearchPlotter/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGBA")
    except Exception:
        return None


def add_keyless_map_background(ax: plt.Axes, tile_mode: str) -> bool:
    """Fetch & stitch real XYZ map tiles without any API key."""
    if tile_mode == "none":
        return False

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    span_x = max(x1 - x0, 500.0)

    # Choose zoom level so ~4 to 7 tiles span the viewport width
    world_m = 2.0 * math.pi * MERCATOR_R
    z = int(np.clip(round(math.log2(world_m / span_x * 4.5)), 6, 15))

    tx0, ty1 = _mercator_to_tile_xy(x0, y0, z)
    tx1, ty0 = _mercator_to_tile_xy(x1, y1, z)

    x_min_t = max(0, int(math.floor(tx0)))
    x_max_t = min(2**z - 1, int(math.floor(tx1)))
    y_min_t = max(0, int(math.floor(ty0)))
    y_max_t = min(2**z - 1, int(math.floor(ty1)))

    # Avoid excessive tile downloads if a huge span is passed
    while (x_max_t - x_min_t + 1) * (y_max_t - y_min_t + 1) > 42 and z > 5:
        z -= 1
        tx0, ty1 = _mercator_to_tile_xy(x0, y0, z)
        tx1, ty0 = _mercator_to_tile_xy(x1, y1, z)
        x_min_t = max(0, int(math.floor(tx0)))
        x_max_t = min(2**z - 1, int(math.floor(tx1)))
        y_min_t = max(0, int(math.floor(ty0)))
        y_max_t = min(2**z - 1, int(math.floor(ty1)))

    cols = x_max_t - x_min_t + 1
    rows = y_max_t - y_min_t + 1
    canvas = Image.new("RGBA", (cols * 256, rows * 256), (243, 241, 236, 255))

    if tile_mode == "esri_gray":
        layer_urls = [
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        ]
    else:
        layer_urls = ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"]

    fetched_any = False
    for template in layer_urls:
        for gx, tx in enumerate(range(x_min_t, x_max_t + 1)):
            for gy, ty in enumerate(range(y_min_t, y_max_t + 1)):
                url = template.format(z=z, x=tx, y=ty)
                tile = _fetch_tile_image(url)
                if tile is not None:
                    fetched_any = True
                    canvas.alpha_composite(tile, (gx * 256, gy * 256))

    if not fetched_any:
        print("Warning: Could not download map tiles (offline?); rendering coordinate grid.")
        return False

    left_m, top_m = _tile_xy_to_mercator(x_min_t, y_min_t, z)
    right_m, bottom_m = _tile_xy_to_mercator(x_max_t + 1, y_max_t + 1, z)

    ax.imshow(
        np.asarray(canvas),
        extent=(left_m, right_m, bottom_m, top_m),
        interpolation="bilinear",
        zorder=0,
    )
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    return True


def format_map_axes(ax: plt.Axes, mean_lat_deg: float, scale_km: float = 2.0) -> None:
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda v, _: f"{abs(mercator_to_lon(v)):.2f}°{'E' if mercator_to_lon(v) >= 0 else 'W'}"
        )
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda v, _: f"{abs(mercator_to_lat(v)):.2f}°{'N' if mercator_to_lat(v) >= 0 else 'S'}"
        )
    )
    ax.grid(True, linestyle=":", linewidth=0.6, color="#94A3B8", alpha=0.55, zorder=1)
    ax.tick_params(labelsize=10, colors="#1E293B")
    for spine in ax.spines.values():
        spine.set_edgecolor("#94A3B8")
        spine.set_linewidth(1.0)

    # Classic alternating black/white scale bar in bottom-left
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    bar_len = (scale_km * 1000.0) / max(np.cos(np.radians(mean_lat_deg)), 0.1)
    if bar_len > (x1 - x0) * 0.42:
        raw_target = ((x1 - x0) * 0.22 * np.cos(np.radians(mean_lat_deg))) / 1000.0
        scale_km = max(1.0, round(raw_target / 5.0) * 5.0 if raw_target >= 5 else round(raw_target, 1))
        bar_len = (scale_km * 1000.0) / max(np.cos(np.radians(mean_lat_deg)), 0.1)

    bx = x0 + (x1 - x0) * 0.045
    by = y0 + (y1 - y0) * 0.045
    bh = (y1 - y0) * 0.015
    half = bar_len / 2.0

    ax.add_patch(
        mpatches.Rectangle((bx, by), half, bh, facecolor="#1E293B", edgecolor="#1E293B", lw=1.0, zorder=10)
    )
    ax.add_patch(
        mpatches.Rectangle((bx + half, by), half, bh, facecolor="white", edgecolor="#1E293B", lw=1.0, zorder=10)
    )
    lbl = f"{int(scale_km)} km" if float(scale_km).is_integer() else f"{scale_km:.1f} km"
    ax.text(
        bx + half,
        by + bh * 1.45,
        lbl,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
        zorder=10,
    )


# ---------------------------------------------------------------------------
# Data Loading and Stateless Model Metrics
# ---------------------------------------------------------------------------


def load_labeled_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}

    lat_col = cols.get("latitude") or cols.get("lat")
    lon_col = cols.get("longitude") or cols.get("lon")
    anom_col = cols.get("is_anomaly") or cols.get("anomaly")
    if not (lat_col and lon_col and anom_col):
        raise ValueError(f"Missing required columns in {csv_path}: {list(df.columns)}")

    out = df.copy()
    out["lat"] = pd.to_numeric(out[lat_col], errors="coerce")
    out["lon"] = pd.to_numeric(out[lon_col], errors="coerce")
    out = out.dropna(subset=["lat", "lon"]).copy()
    out["is_anom"] = out[anom_col].astype(bool)

    step_col = cols.get("step")
    out["step"] = out[step_col].astype(int) if step_col else np.arange(len(out), dtype=int)
    out = out.sort_values("step").reset_index(drop=True)

    reason_col = cols.get("anomaly_reason") or cols.get("reason")
    out["reason"] = (
        out[reason_col].fillna("Anomaly").astype(str)
        if reason_col
        else np.where(out["is_anom"], "Anomaly", "Normal")
    )

    rad_col = cols.get("outer_radius") or cols.get("radius")
    start_col = cols.get("start_angle")
    end_col = cols.get("end_angle")
    if rad_col and start_col and end_col:
        raw_rad = pd.to_numeric(out[rad_col], errors="coerce")
        scale = 1000.0 if raw_rad.dropna().median() < 100 else 1.0
        out["radius_m"] = raw_rad * scale
        out["start_angle"] = pd.to_numeric(out[start_col], errors="coerce")
        out["end_angle"] = pd.to_numeric(out[end_col], errors="coerce")
        out["has_sector"] = out[["radius_m", "start_angle", "end_angle"]].notna().all(axis=1)
    else:
        out["has_sector"] = False

    # Optional ground-truth GPS columns if present
    t_lat = cols.get("true_lat") or cols.get("true_latitude") or cols.get("gps_lat")
    t_lon = cols.get("true_lon") or cols.get("true_longitude") or cols.get("gps_lon")
    if t_lat and t_lon:
        out["true_lat"] = pd.to_numeric(out[t_lat], errors="coerce")
        out["true_lon"] = pd.to_numeric(out[t_lon], errors="coerce")

    out["x"], out["y"] = lonlat_to_mercator(out["lon"].to_numpy(), out["lat"].to_numpy())
    return out


def evaluate_stateless_rf(df: pd.DataFrame) -> dict:
    """Train & evaluate the stateless Random Forest on the chronological test split."""
    split_idx = int(len(df) * 0.8)
    feat_df = pd.DataFrame(index=df.index)

    if "radius_m" in df.columns:
        feat_df["radius_m"] = df["radius_m"].fillna(df["radius_m"].median())
    if "start_angle" in df.columns and "end_angle" in df.columns:
        s = df["start_angle"].fillna(0.0)
        e = df["end_angle"].fillna(0.0)
        span = (e - s) % 360.0
        span = np.where(span == 0, 360.0, span)
        mid = np.radians((s + span / 2.0) % 360.0)
        feat_df["sector_span"] = span
        feat_df["mid_sin"] = np.sin(mid)
        feat_df["mid_cos"] = np.cos(mid)

    # Include any additional non-spatial, non-temporal numeric signaling columns
    excluded = {
        "lat", "lon", "latitude", "longitude", "x", "y",
        "true_lat", "true_lon", "true_latitude", "true_longitude", "gps_lat", "gps_lon",
        "step", "timestamp", "datetime", "time", "ts",
        "is_anom", "is_anomaly", "anomaly", "label",
    }
    for col in df.columns:
        if col.lower() in excluded or col in feat_df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feat_df[col] = df[col].fillna(df[col].median())

    if feat_df.shape[1] == 0:
        raise ValueError("No stateless numeric features available to train Random Forest.")

    X_train, y_train = feat_df.iloc[:split_idx], df["is_anom"].iloc[:split_idx].astype(int)
    test_df = df.iloc[split_idx:].copy()
    X_test = feat_df.iloc[split_idx:]

    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    probs = rf.predict_proba(X_test)[:, 1]

    test_df["rf_050"] = probs >= 0.50
    test_df["rf_060"] = probs >= 0.60

    valid_mask = ~test_df["is_anom"]
    kept_050 = float((~test_df.loc[valid_mask, "rf_050"]).mean() * 100.0)
    kept_060 = float((~test_df.loc[valid_mask, "rf_060"]).mean() * 100.0)

    # Distance metrics on test split
    raw_test_km = path_length_km(test_df["lat"].to_numpy(), test_df["lon"].to_numpy())
    cleaned_050 = test_df[~test_df["rf_050"]]
    cleaned_test_km = path_length_km(cleaned_050["lat"].to_numpy(), cleaned_050["lon"].to_numpy())

    true_test_km = None
    if "true_lat" in test_df.columns and "true_lon" in test_df.columns:
        gt = test_df.dropna(subset=["true_lat", "true_lon"])
        if len(gt) >= 2:
            true_test_km = path_length_km(gt["true_lat"].to_numpy(), gt["true_lon"].to_numpy())

    # Subtype recall breakdown
    anom_test = test_df[test_df["is_anom"]]
    speed_mask = anom_test["reason"].str.lower().str.contains("speed|spike|teleport|jump")
    ping_mask = anom_test["reason"].str.lower().str.contains("ping|pong|bounce|flicker")

    speed_050 = float(anom_test.loc[speed_mask, "rf_050"].mean() * 100.0) if speed_mask.any() else 0.0
    speed_060 = float(anom_test.loc[speed_mask, "rf_060"].mean() * 100.0) if speed_mask.any() else 0.0
    ping_050 = float(anom_test.loc[ping_mask, "rf_050"].mean() * 100.0) if ping_mask.any() else 0.0
    ping_060 = float(anom_test.loc[ping_mask, "rf_060"].mean() * 100.0) if ping_mask.any() else 0.0

    return {
        "raw_test_km": raw_test_km,
        "cleaned_test_km": cleaned_test_km,
        "true_test_km": true_test_km,
        "kept_050": kept_050,
        "kept_060": kept_060,
        "speed_050": speed_050,
        "speed_060": speed_060,
        "ping_050": ping_050,
        "ping_060": ping_060,
    }


# ---------------------------------------------------------------------------
# Plot 1: Geodesic Sector-Arc Geometry on Map
# ---------------------------------------------------------------------------


def plot_sector_arc_map(
    df: pd.DataFrame, step_start: int, step_end: int, tile_mode: str, out_path: Path, dpi: int
) -> None:
    win = df[df["step"].between(step_start, step_end)].copy()
    if win.empty:
        win = df.iloc[: min(40, len(df))].copy()
    s0, s1 = int(win["step"].min()), int(win["step"].max())

    clean = win[~win["is_anom"]].copy()
    anom = win[win["is_anom"]].copy()

    raw_km = path_length_km(win["lat"].to_numpy(), win["lon"].to_numpy())
    clean_km = path_length_km(clean["lat"].to_numpy(), clean["lon"].to_numpy())

    fig, ax = plt.subplots(figsize=(9.2, 6.2), constrained_layout=True)
    ax.set_facecolor("#F3F1EC")

    all_px, all_py = [], []
    if win["has_sector"].any():
        sectors = win[win["has_sector"]].drop_duplicates(
            subset=["lat", "lon", "radius_m", "start_angle", "end_angle", "is_anom"]
        )
        for _, row in sectors.iterrows():
            p_lon, p_lat = build_sector_polygon_lonlat(
                row["lat"], row["lon"], row["radius_m"], row["start_angle"], row["end_angle"]
            )
            px, py = lonlat_to_mercator(p_lon, p_lat)
            all_px.extend(px)
            all_py.extend(py)

            if row["is_anom"]:
                ax.fill(px, py, facecolor="#E63946", alpha=0.22, zorder=2)
                ax.plot(px, py, color="#E63946", linestyle="--", linewidth=1.3, alpha=0.75, zorder=2)
            else:
                ax.fill(px, py, facecolor="#7AA7E9", alpha=0.22, zorder=2)
                ax.plot(px, py, color="#6096E6", linestyle="-", linewidth=1.1, alpha=0.65, zorder=2)

    # Raw ping-pong dashed red vs Cleaned solid dark navy
    ax.plot(win["x"], win["y"], color="#DC2626", ls="--", lw=2.1, alpha=0.9, zorder=4)
    ax.plot(clean["x"], clean["y"], color="#0F294A", ls="-", lw=3.0, zorder=5)

    ax.scatter(clean["x"], clean["y"], s=72, facecolor="#1D4ED8", edgecolor="white", lw=1.5, zorder=6)
    ax.scatter(anom["x"], anom["y"], s=92, marker="X", facecolor="#DC2626", edgecolor="white", lw=1.2, zorder=7)

    xs = np.concatenate([win["x"].to_numpy(), np.array(all_px)]) if all_px else win["x"].to_numpy()
    ys = np.concatenate([win["y"].to_numpy(), np.array(all_py)]) if all_py else win["y"].to_numpy()
    pad_x = max(xs.max() - xs.min(), 1200.0) * 0.14
    pad_y = max(ys.max() - ys.min(), 1200.0) * 0.16
    ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax.set_ylim(ys.min() - pad_y, ys.max() + pad_y)

    add_keyless_map_background(ax, tile_mode)
    format_map_axes(ax, float(win["lat"].mean()), scale_km=2.0)

    if not clean.empty and clean["has_sector"].any():
        v_row = clean[clean["has_sector"]].iloc[0]
        v_rad_km = v_row["radius_m"] / 1000.0
        ax.annotate(
            f"Valid Serving Tower\n(Radius {v_rad_km:.1f} km, {int(v_row['start_angle'])}°–{int(v_row['end_angle'])}°)",
            xy=(v_row["x"], v_row["y"]),
            xytext=(-18, 36),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="semibold",
            color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#60A5FA", lw=1.2, alpha=0.96),
            arrowprops=dict(arrowstyle="-|>", color="#1D4ED8", lw=1.4, shrinkA=0, shrinkB=5),
            zorder=9,
        )

    glitch_label = "Glitch Sector Beam"
    if not anom.empty:
        cx_c, cy_c = clean["x"].mean(), clean["y"].mean()
        dists = np.hypot(anom["x"] - cx_c, anom["y"] - cy_c)
        a_row = anom.loc[dists.idxmax()]
        jump_km = float(
            np.min(haversine_m(clean["lat"].to_numpy(), clean["lon"].to_numpy(), a_row["lat"], a_row["lon"])) / 1000.0
        )
        sec_txt = ""
        if a_row["has_sector"]:
            g_km = a_row["radius_m"] / 1000.0
            glitch_label = f"Glitch Sector Beam ({g_km:.1f} km)"
            sec_txt = f"{g_km:.1f} km sector • "

        ax.annotate(
            f"Anomalous Tower Jump (+{jump_km:.1f} km)\n{sec_txt}{raw_km:.1f} → {clean_km:.1f} km cleaned",
            xy=(a_row["x"], a_row["y"]),
            xytext=(24, -46),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="semibold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF5F5", edgecolor="#F87171", lw=1.2, alpha=0.96),
            arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=1.4, shrinkA=0, shrinkB=5),
            zorder=9,
        )

    handles = [
        Line2D([0], [0], color="#0F294A", lw=3.0, label=f"Cleaned Path ({clean_km:.1f} km)"),
        Line2D([0], [0], color="#DC2626", lw=2.1, ls="--", label=f"Anomalous Ping-Pong ({raw_km:.1f} km raw)"),
        mpatches.Patch(facecolor="#7AA7E9", edgecolor="#6096E6", alpha=0.35, label="Valid Sector Beam"),
        mpatches.Patch(facecolor="#E63946", edgecolor="#E63946", ls="--", alpha=0.35, label=glitch_label),
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=9.5,
    )
    ax.set_title(
        f"Geodesic Sector-Arc Geometry on Map (Steps {s0}–{s1})",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 2: Single-Panel Before vs. After Trajectory on Actual Map
# ---------------------------------------------------------------------------


def plot_before_after_corridor_map(
    df: pd.DataFrame, window_size: int, tile_mode: str, out_path: Path, dpi: int
) -> None:
    # Pick the contiguous window with the largest single teleport jump for visual clarity
    best_win = df.iloc[: min(len(df), window_size)].copy()
    best_jump_km = -1.0
    stride = max(1, window_size // 4)
    for i in range(0, max(1, len(df) - window_size + 1), stride):
        chunk = df.iloc[i : i + window_size]
        if chunk["is_anom"].sum() < 2 or (~chunk["is_anom"]).sum() < 5:
            continue
        clean_c = chunk[~chunk["is_anom"]]
        anom_c = chunk[chunk["is_anom"]]
        max_j = float(
            np.max(
                [
                    np.min(haversine_m(clean_c["lat"].to_numpy(), clean_c["lon"].to_numpy(), r.lat, r.lon))
                    for r in anom_c.itertuples()
                ]
            )
            / 1000.0
        )
        if max_j > best_jump_km:
            best_jump_km = max_j
            best_win = chunk.copy()

    clean = best_win[~best_win["is_anom"]].copy()
    anom = best_win[best_win["is_anom"]].copy()

    raw_km = path_length_km(best_win["lat"].to_numpy(), best_win["lon"].to_numpy())
    clean_km = path_length_km(clean["lat"].to_numpy(), clean["lon"].to_numpy())
    cut_pct = ((raw_km - clean_km) / raw_km * 100.0) if raw_km > 0 else 0.0

    fig, ax = plt.subplots(figsize=(8.6, 6.4), constrained_layout=True)
    ax.set_facecolor("#F3F1EC")

    # Raw network log zig-zags
    ax.plot(
        best_win["x"],
        best_win["y"],
        color="#EA6A2B",
        linestyle="--",
        linewidth=2.0,
        alpha=0.85,
        zorder=3,
        label=f"Raw Network Log ({raw_km:,.0f} km logged)",
    )

    # Cleaned travel path
    ax.plot(
        clean["x"],
        clean["y"],
        color="#239688",
        linestyle="-",
        linewidth=3.0,
        zorder=4,
        label=f"Cleaned Travel Path ({clean_km:,.0f} km, −{cut_pct:.0f}%)",
    )

    # Retained valid towers and removed anomalous jumps
    ax.scatter(
        clean["x"],
        clean["y"],
        s=52,
        facecolor="#0F3D68",
        edgecolor="white",
        linewidth=1.1,
        zorder=5,
        label="Valid Cell Tower",
    )
    ax.scatter(
        anom["x"],
        anom["y"],
        s=78,
        marker="X",
        facecolor="#EA6A2B",
        edgecolor="white",
        linewidth=1.0,
        zorder=6,
        label=f"Removed Anomaly (n = {len(anom)})",
    )

    pad_x = max(best_win["x"].max() - best_win["x"].min(), 5000.0) * 0.14
    pad_y = max(best_win["y"].max() - best_win["y"].min(), 5000.0) * 0.16
    ax.set_xlim(best_win["x"].min() - pad_x, best_win["x"].max() + pad_x)
    ax.set_ylim(best_win["y"].min() - pad_y, best_win["y"].max() + pad_y)

    add_keyless_map_background(ax, tile_mode)
    span_km = (best_win["x"].max() - best_win["x"].min()) * np.cos(np.radians(best_win["lat"].mean())) / 1000.0
    format_map_axes(ax, float(best_win["lat"].mean()), scale_km=max(2.0, round(span_km * 0.18 / 5) * 5 or 5.0))

    # Start / End callouts
    if len(clean) >= 2:
        ax.annotate(
            "Start",
            xy=(clean["x"].iloc[0], clean["y"].iloc[0]),
            xytext=(-12, -24),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0F3D68",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#93C5FD", lw=1.0, alpha=0.92),
            arrowprops=dict(arrowstyle="-|>", color="#0F3D68", lw=1.2),
            zorder=8,
        )
        ax.annotate(
            "End",
            xy=(clean["x"].iloc[-1], clean["y"].iloc[-1]),
            xytext=(-12, 22),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0F3D68",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#93C5FD", lw=1.0, alpha=0.92),
            arrowprops=dict(arrowstyle="-|>", color="#0F3D68", lw=1.2),
            zorder=8,
        )

    # Furthest teleport callout
    if not anom.empty and not clean.empty:
        jump_dists = np.array(
            [
                np.min(haversine_m(clean["lat"].to_numpy(), clean["lon"].to_numpy(), r.lat, r.lon)) / 1000.0
                for r in anom.itertuples()
            ]
        )
        far_idx = anom.index[int(np.argmax(jump_dists))]
        far = anom.loc[far_idx]
        max_j = float(np.max(jump_dists))
        ax.annotate(
            f"False {max_j:.0f} km teleport\nto distant tower (caught by model)",
            xy=(far["x"], far["y"]),
            xytext=(-115, -6),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="semibold",
            color="#9A3412",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor="#FB923C", lw=1.2, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color="#EA6A2B", lw=1.4),
            zorder=8,
        )

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=9.5,
    )
    ax.set_title(
        f"Before vs. After Trajectory Cleaning on Map ({cut_pct:.0f}% Jump Noise Cut)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 3: Single-Panel Model & Distance Charts
# ---------------------------------------------------------------------------


def plot_distance_bar_chart(metrics: dict, out_path: Path, dpi: int) -> None:
    """Single-panel replication of Picture 1 Panel A."""
    raw_km = metrics["raw_test_km"]
    clean_km = metrics["cleaned_test_km"]
    true_km = metrics["true_test_km"]

    labels = ["Raw Network\nLog", "Cleaned by\nOur Model"]
    values = [raw_km, clean_km]
    colors = ["#E86A33", "#1568C9"]

    if true_km is not None:
        labels.append("True Physical\nRoute")
        values.append(true_km)
        colors.append("#239688")

    removed_km = max(raw_km - clean_km, 0.0)
    removed_pct = (removed_km / raw_km * 100.0) if raw_km > 0 else 0.0

    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    bars = ax.bar(labels, values, width=0.46, color=colors, zorder=3)

    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", linestyle=":", linewidth=0.8, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#93C5FD")
    ax.spines["bottom"].set_color("#93C5FD")
    ax.tick_params(labelsize=11, colors="#0F172A")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.02,
            f"{val:,.0f} km",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
        )

    ax.annotate(
        f"−{removed_km:,.0f} km (−{removed_pct:.0f}%)\nfake zig-zag distance\neliminated",
        xy=(bars[1].get_x() + bars[1].get_width(), clean_km * 0.92),
        xytext=(16, 46),
        textcoords="offset points",
        fontsize=10,
        fontweight="semibold",
        color="#1568C9",
        arrowprops=dict(arrowstyle="->", color="#1568C9", lw=1.4),
    )

    ax.set_ylabel("Total Logged Path Length (km)", fontsize=11.5, color="#0F172A")
    ax.set_title(
        "Fake Zig-Zag Distance Removed (Test Set)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_errors_caught_chart(metrics: dict, out_path: Path, dpi: int) -> None:
    """Single-panel replication of Picture 1 Panel B."""
    categories = [
        "Impossible Speed Spikes\n(e.g., 10–200 km jump in 1s)",
        "Local Ping-Pong Bounces\n(rapid A → B → A flicker)",
    ]
    balanced_vals = [metrics["speed_050"], metrics["ping_050"]]
    conservative_vals = [metrics["speed_060"], metrics["ping_060"]]

    x = np.arange(len(categories))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.8, 5.4), constrained_layout=True)
    b1 = ax.bar(
        x - width / 2.0,
        balanced_vals,
        width=width,
        color="#1568C9",
        zorder=3,
        label=f"Balanced Filter (keeps {metrics['kept_050']:.1f}% valid data)",
    )
    b2 = ax.bar(
        x + width / 2.0,
        conservative_vals,
        width=width,
        color="#F4A261",
        zorder=3,
        label=f"Conservative Filter (keeps {metrics['kept_060']:.1f}% valid data)",
    )

    top_y = max(max(balanced_vals + conservative_vals) * 1.25, 72.0)
    ax.set_ylim(0, top_y)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10.5, color="#0F172A")
    ax.grid(axis="y", linestyle=":", linewidth=0.8, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#93C5FD")
    ax.spines["bottom"].set_color("#93C5FD")
    ax.tick_params(axis="y", labelsize=11, colors="#0F172A")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + top_y * 0.02,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_ylabel("Anomalous Rows Caught (%)", fontsize=11.5, color="#0F172A")
    ax.set_title(
        "Errors Caught Without Previous GPS History",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=9.5,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    args = parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": "white"})

    df = load_labeled_dataset(args.csv)
    metrics = evaluate_stateless_rf(df)
    if args.true_km is not None:
        metrics["true_test_km"] = args.true_km

    plot_sector_arc_map(
        df=df,
        step_start=args.step_start,
        step_end=args.step_end,
        tile_mode=args.tiles,
        out_path=args.out_dir / "1_sector_arc_geometry_map.png",
        dpi=args.dpi,
    )
    plot_before_after_corridor_map(
        df=df,
        window_size=args.corridor_window,
        tile_mode=args.tiles,
        out_path=args.out_dir / "2_before_after_trajectory_map.png",
        dpi=args.dpi,
    )
    plot_distance_bar_chart(
        metrics=metrics,
        out_path=args.out_dir / "3a_zigzag_distance_removed.png",
        dpi=args.dpi,
    )
    plot_errors_caught_chart(
        metrics=metrics,
        out_path=args.out_dir / "3b_errors_caught_by_subtype.png",
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()