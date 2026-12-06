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


EARTH_RADIUS_M = 6_371_000.0
MERCATOR_R = 6_378_137.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a square 300 DPI zoomed geodesic sector-arc close-up for the poster."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/data-labeled.csv"),
        help="Path to labeled trajectory CSV (default: data/data-labeled.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/poster/3_sector_arc_closeup.png"),
        help="Output PNG path (default: figures/poster/3_sector_arc_closeup.png).",
    )
    parser.add_argument(
        "--center-step",
        type=int,
        default=None,
        help="Optional step index of the anomaly to zoom into (defaults to Erding anomaly / biggest jump).",
    )
    parser.add_argument(
        "--half-window",
        type=int,
        default=8,
        help="Number of steps before and after the anomaly to include in the close-up (default: 8).",
    )
    parser.add_argument(
        "--tiles",
        choices=["esri_gray", "osm", "none"],
        default="esri_gray",
        help="Keyless map tile source: 'esri_gray' (default), 'osm', or 'none'.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Export resolution in DPI (default: 300).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Geodesic & Projection Utilities
# ---------------------------------------------------------------------------


def haversine_m(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def destination_point(
    lat_deg: float, lon_deg: float, bearing_deg: np.ndarray | float, distance_m: float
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
    n_arc: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Build geodesic wedge coordinates handling 0°/360° North wraparound."""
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


def lonlat_to_mercator(lon: np.ndarray | float, lat: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    x = MERCATOR_R * np.radians(lon)
    lat_c = np.clip(lat, -85.05112878, 85.05112878)
    y = MERCATOR_R * np.log(np.tan(np.pi / 4.0 + np.radians(lat_c) / 2.0))
    return x, y


def mercator_to_lon(x: float) -> float:
    return float(np.degrees(x / MERCATOR_R))


def mercator_to_lat(y: float) -> float:
    return float(np.degrees(2.0 * np.arctan(np.exp(y / MERCATOR_R)) - np.pi / 2.0))


# ---------------------------------------------------------------------------
# Keyless Web Mercator Tile Stitcher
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


def _fetch_tile(url: str) -> Image.Image | None:
    req = urllib.request.Request(url, headers={"User-Agent": "PosterSectorCloseup/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGBA")
    except Exception:
        return None


def add_keyless_basemap(ax: plt.Axes, tile_mode: str) -> bool:
    if tile_mode == "none":
        return False

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    span_x = max(x1 - x0, 500.0)

    world_m = 2.0 * math.pi * MERCATOR_R
    z = int(np.clip(round(math.log2(world_m / span_x * 4.2)), 8, 15))

    tx0, ty1 = _mercator_to_tile_xy(x0, y0, z)
    tx1, ty0 = _mercator_to_tile_xy(x1, y1, z)
    x_min_t, x_max_t = max(0, int(math.floor(tx0))), min(2**z - 1, int(math.floor(tx1)))
    y_min_t, y_max_t = max(0, int(math.floor(ty0))), min(2**z - 1, int(math.floor(ty1)))

    while (x_max_t - x_min_t + 1) * (y_max_t - y_min_t + 1) > 36 and z > 7:
        z -= 1
        tx0, ty1 = _mercator_to_tile_xy(x0, y0, z)
        tx1, ty0 = _mercator_to_tile_xy(x1, y1, z)
        x_min_t, x_max_t = max(0, int(math.floor(tx0))), min(2**z - 1, int(math.floor(tx1)))
        y_min_t, y_max_t = max(0, int(math.floor(ty0))), min(2**z - 1, int(math.floor(ty1)))

    cols = x_max_t - x_min_t + 1
    rows = y_max_t - y_min_t + 1
    canvas = Image.new("RGBA", (cols * 256, rows * 256), (243, 241, 236, 255))

    urls = (
        [
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        ]
        if tile_mode == "esri_gray"
        else ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"]
    )

    ok = False
    for tmpl in urls:
        for gx, tx in enumerate(range(x_min_t, x_max_t + 1)):
            for gy, ty in enumerate(range(y_min_t, y_max_t + 1)):
                tile = _fetch_tile(tmpl.format(z=z, x=tx, y=ty))
                if tile is not None:
                    ok = True
                    canvas.alpha_composite(tile, (gx * 256, gy * 256))

    if not ok:
        print("Warning: Map tiles unreachable; drawing coordinate grid fallback.")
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


def draw_scale_bar(ax: plt.Axes, mean_lat_deg: float) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    cos_lat = max(np.cos(np.radians(mean_lat_deg)), 0.1)
    approx_km = ((x1 - x0) * 0.24 * cos_lat) / 1000.0
    km = max(1.0, float(round(approx_km)))
    bar_len = (km * 1000.0) / cos_lat

    bx = x0 + (x1 - x0) * 0.05
    by = y0 + (y1 - y0) * 0.05
    bh = (y1 - y0) * 0.018
    half = bar_len / 2.0

    ax.add_patch(
        mpatches.Rectangle((bx, by), half, bh, facecolor="#0F172A", edgecolor="#0F172A", lw=1.0, zorder=10)
    )
    ax.add_patch(
        mpatches.Rectangle((bx + half, by), half, bh, facecolor="white", edgecolor="#0F172A", lw=1.0, zorder=10)
    )
    ax.text(
        bx + half,
        by + bh * 1.45,
        f"{int(km)} km",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
        zorder=10,
    )


# ---------------------------------------------------------------------------
# Data Loading & Target Anomaly Selection
# ---------------------------------------------------------------------------


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}

    lat_col = cols.get("latitude") or cols.get("lat")
    lon_col = cols.get("longitude") or cols.get("lon")
    anom_col = cols.get("is_anomaly") or cols.get("anomaly")
    if not (lat_col and lon_col and anom_col):
        raise ValueError(f"Missing latitude/longitude/is_anomaly columns in {list(df.columns)}")

    out = df.dropna(subset=[lat_col, lon_col]).copy()
    out["lat"] = out[lat_col].astype(float)
    out["lon"] = out[lon_col].astype(float)
    out["is_anom"] = out[anom_col].astype(bool)

    step_col = cols.get("step")
    out["step"] = out[step_col].astype(int) if step_col else np.arange(len(out), dtype=int)
    out = out.sort_values("step").reset_index(drop=True)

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

    out["x"], out["y"] = lonlat_to_mercator(out["lon"].to_numpy(), out["lat"].to_numpy())
    return out


def select_closeup_window(
    df: pd.DataFrame, center_step: int | None, half_window: int
) -> tuple[pd.DataFrame, pd.Series]:
    anom_df = df[df["is_anom"]]
    if anom_df.empty:
        raise ValueError("No anomalies found in dataset.")

    if center_step is not None:
        idx = int((anom_df["step"] - center_step).abs().idxmin())
        target = df.loc[idx]
    else:
        # Look first near Erding, Bavaria (~48.305°N, 11.907°E) to match Graph 1's focal point
        erding_dist_km = haversine_m(
            anom_df["lat"].to_numpy(), anom_df["lon"].to_numpy(), 48.305, 11.907
        ) / 1000.0
        near_erding = anom_df[erding_dist_km <= 8.0]
        candidates = near_erding if not near_erding.empty else anom_df

        # Prefer an anomaly with valid sector geometry and a clear jump from neighboring valid points
        best_idx = candidates.index[0]
        best_score = -1.0
        for r in candidates.itertuples():
            pos = int(df.index.get_loc(r.Index))
            local = df.iloc[max(0, pos - half_window) : min(len(df), pos + half_window + 1)]
            valid_local = local[~local["is_anom"]]
            if len(valid_local) < 2:
                continue
            jump_km = float(
                np.min(
                    haversine_m(valid_local["lat"].to_numpy(), valid_local["lon"].to_numpy(), r.lat, r.lon)
                )
                / 1000.0
            )
            sector_bonus = 5.0 if getattr(r, "has_sector", False) else 0.0
            score = jump_km + sector_bonus
            if score > best_score:
                best_score = score
                best_idx = r.Index
        target = df.loc[best_idx]

    center_pos = int(df.index.get_loc(target.name))
    win = df.iloc[max(0, center_pos - half_window) : min(len(df), center_pos + half_window + 1)].copy()
    return win, target


# ---------------------------------------------------------------------------
# Square Poster Figure Generator
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    plt.rcParams.update({"font.family": "sans-serif", "figure.facecolor": "white"})

    df = load_data(args.csv)
    win, target = select_closeup_window(df, args.center_step, args.half_window)

    clean = win[~win["is_anom"]].copy()
    anom = win[win["is_anom"]].copy()

    fig, ax = plt.subplots(figsize=(6.4, 6.4), constrained_layout=True)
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

            is_target = np.isclose(row["lat"], target["lat"]) and np.isclose(row["lon"], target["lon"])
            if row["is_anom"]:
                ax.fill(px, py, facecolor="#E63946", alpha=0.28 if is_target else 0.16, zorder=3)
                ax.plot(px, py, color="#DC2626", ls="--", lw=1.6 if is_target else 1.1, alpha=0.85, zorder=3)
            else:
                ax.fill(px, py, facecolor="#60A5FA", alpha=0.22, zorder=2)
                ax.plot(px, py, color="#3B82F6", ls="-", lw=1.1, alpha=0.65, zorder=2)

    # Raw zig-zag detour (dashed red) vs Cleaned corridor (solid navy)
    ax.plot(win["x"], win["y"], color="#DC2626", ls="--", lw=2.3, alpha=0.9, zorder=4)
    ax.plot(clean["x"], clean["y"], color="#0F294A", ls="-", lw=3.2, zorder=5)

    # Valid towers vs Anomalous jump markers
    ax.scatter(clean["x"], clean["y"], s=80, facecolor="#1D4ED8", edgecolor="white", lw=1.5, zorder=6)
    ax.scatter(anom["x"], anom["y"], s=105, marker="X", facecolor="#DC2626", edgecolor="white", lw=1.3, zorder=7)

    # Compute square viewport around the close-up geometry
    xs = np.concatenate([win["x"].to_numpy(), np.array(all_px)]) if all_px else win["x"].to_numpy()
    ys = np.concatenate([win["y"].to_numpy(), np.array(all_py)]) if all_py else win["y"].to_numpy()
    cx, cy = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
    half_span = max(xs.max() - xs.min(), ys.max() - ys.min(), 1800.0) * 0.62
    ax.set_xlim(cx - half_span, cx + half_span)
    ax.set_ylim(cy - half_span, cy + half_span)
    ax.set_aspect("equal")

    add_keyless_basemap(ax, args.tiles)

    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{abs(mercator_to_lon(v)):.2f}°{'E' if mercator_to_lon(v) >= 0 else 'W'}")
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{abs(mercator_to_lat(v)):.2f}°{'N' if mercator_to_lat(v) >= 0 else 'S'}")
    )
    ax.locator_params(axis="x", nbins=4)
    ax.locator_params(axis="y", nbins=4)
    ax.grid(True, linestyle=":", linewidth=0.6, color="#94A3B8", alpha=0.55, zorder=1)
    ax.tick_params(labelsize=9.5, colors="#1E293B")

    handles = [
        Line2D([0], [0], color="#0F294A", lw=3.0, label="Cleaned Corridor"),
        Line2D([0], [0], color="#DC2626", lw=2.2, ls="--", label="Anomalous Jump"),
        mpatches.Patch(facecolor="#60A5FA", edgecolor="#3B82F6", alpha=0.35, label="Valid Sector Beam"),
        mpatches.Patch(facecolor="#E63946", edgecolor="#DC2626", ls="--", alpha=0.35, label="Glitch Sector Beam"),
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fontsize=8.8,
    )

    draw_scale_bar(ax, float(win["lat"].mean()))
    ax.set_title(
        f"Sector-Arc Geometry Close-Up (Step {int(target['step'])})",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    plt.close(fig)
    print(f"Saved square close-up map to: {args.out}")


if __name__ == "__main__":
    main()