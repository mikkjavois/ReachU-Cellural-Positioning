import numpy as np
import pandas as pd


def haversine_vectorized(lat1, lon1, lat2, lon2):
    """Calculates great-circle distance in meters between two lat/lon points."""
    R = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    )
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def calculate_bearing(lat1, lon1, lat2, lon2):
    """Calculates bearing (azimuth in degrees 0..360) from point 1 to point 2."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)

    y = np.sin(dlam) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam)
    bearing = np.degrees(np.arctan2(y, x))
    return (bearing + 360.0) % 360.0


def is_angle_in_arc(angle, start_angle, end_angle, side_lobe_margin_deg=15.0):
    """Checks if a bearing angle falls within an ARC sector beam, handling wide sectors and 0/360 wraparound."""
    if pd.isna(start_angle) or pd.isna(end_angle):
        return True

    start_f = float(start_angle)
    end_f = float(end_angle)

    # 1. Measure nominal arc span
    width = (end_f - start_f) % 360.0

    # Handle full 360 coverage or wide sector expansion
    if (width == 0 and start_f == end_f) or (
        width + 2 * side_lobe_margin_deg >= 360.0
    ):
        return True

    # 2. Expand sector bounds by side-lobe margin
    start = (start_f - side_lobe_margin_deg) % 360.0
    end = (end_f + side_lobe_margin_deg) % 360.0

    if start <= end:
        return start <= angle <= end
    else:
        # Crosses North boundary (360 -> 0)
        return angle >= start or angle <= end


def get_effective_cell_radius(
    cell_lat,
    cell_lon,
    target_lat,
    target_lon,
    outer_radius,
    start_angle,
    end_angle,
    geom_type="ARC",
    backlobe_factor=0.20,
    side_lobe_margin_deg=15.0,
):
    """Returns outer_radius in-sector, or (outer_radius * backlobe_factor) out-of-sector."""
    r_max = outer_radius if (pd.notnull(outer_radius) and outer_radius > 0) else 500.0

    if str(geom_type).upper() != "ARC":
        return r_max

    bearing = calculate_bearing(cell_lat, cell_lon, target_lat, target_lon)

    if is_angle_in_arc(
        bearing,
        start_angle,
        end_angle,
        side_lobe_margin_deg=side_lobe_margin_deg,
    ):
        return r_max
    else:
        return r_max * backlobe_factor


def is_within_cell_overlap_arc(
    row1, row2, overlap_factor=2.0, backlobe_factor=0.20, max_same_site_dist=50.0
):
    """Evaluates if two cell locations overlap directionally based on sector ARC geometry."""
    lat1, lon1 = row1["latitude"], row1["longitude"]
    lat2, lon2 = row2["latitude"], row2["longitude"]

    dist = haversine_vectorized(lat1, lon1, lat2, lon2)
    if dist <= max_same_site_dist:
        return True, dist

    r1_eff = get_effective_cell_radius(
        lat1,
        lon1,
        lat2,
        lon2,
        row1.get("outer_radius"),
        row1.get("start_angle"),
        row1.get("end_angle"),
        geom_type=row1.get("geometry_type", "ARC"),
        backlobe_factor=backlobe_factor,
    )
    r2_eff = get_effective_cell_radius(
        lat2,
        lon2,
        lat1,
        lon1,
        row2.get("outer_radius"),
        row2.get("start_angle"),
        row2.get("end_angle"),
        geom_type=row2.get("geometry_type", "ARC"),
        backlobe_factor=backlobe_factor,
    )

    allowed_dist = (r1_eff + r2_eff) * overlap_factor
    return dist <= allowed_dist, dist


def collapse_records_to_segments(df, loc_col="eci_nci"):
    """Parses timestamps, sorts chronologically, and collapses consecutive identical cell records into segments."""
    df = df.copy()

    # Parse datetime before sorting to prevent lexicographical sorting issues
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp_dt").reset_index(drop=True)

    df["loc_change"] = (df[loc_col] != df[loc_col].shift()).astype(int)
    df["segment_id"] = df["loc_change"].cumsum()

    # Aggregate spatial parameters per segment
    segments = (
        df.groupby("segment_id")
        .agg(
            eci_nci=(loc_col, "first"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            geometry_type=("geometry_type", "first"),
            start_angle=("start_angle", "first"),
            end_angle=("end_angle", "first"),
            outer_radius=("outer_radius", "first"),
            inner_radius=("inner_radius", "first"),
            start_time=("timestamp_dt", "min"),
            end_time=("timestamp_dt", "max"),
            record_count=("timestamp_dt", "count"),
        )
        .reset_index()
    )

    # Decoupled index collection using groupby indices dictionary
    seg_indices = df.groupby("segment_id").indices
    segments["record_indices"] = [
        list(seg_indices[sid]) for sid in segments["segment_id"]
    ]

    return df, segments

def calculate_min_travel_distance(seg1, seg2, backlobe_factor=0.20):
    """Calculates the minimum physical distance a device must travel between two cell sectors."""
    d = haversine_vectorized(
        seg1["latitude"],
        seg1["longitude"],
        seg2["latitude"],
        seg2["longitude"],
    )

    # Use directional radii based on ARC azimuth alignment
    r1_eff = get_effective_cell_radius(
        seg1["latitude"],
        seg1["longitude"],
        seg2["latitude"],
        seg2["longitude"],
        seg1.get("outer_radius"),
        seg1.get("start_angle"),
        seg1.get("end_angle"),
        geom_type=seg1.get("geometry_type", "ARC"),
        backlobe_factor=backlobe_factor,
    )

    r2_eff = get_effective_cell_radius(
        seg2["latitude"],
        seg2["longitude"],
        seg1["latitude"],
        seg1["longitude"],
        seg2.get("outer_radius"),
        seg2.get("start_angle"),
        seg2.get("end_angle"),
        geom_type=seg2.get("geometry_type", "ARC"),
        backlobe_factor=backlobe_factor,
    )

    return max(0.0, d - r1_eff - r2_eff)

def detect_trajectory_anomalies(
    df,
    loc_col="eci_nci",
    max_lookahead_segments=5,
    max_detour_duration_sec=300,
    max_speed_m_s=50.0,
    overlap_factor=2.0,
    backlobe_factor=0.20,
) -> pd.DataFrame:
    """Detects trajectory hopping anomalies and labels records for removal."""
    df, segments = collapse_records_to_segments(df, loc_col=loc_col)
    anom_segment_ids = set()
    n_seg = len(segments)

    # --- PASS 1: Detect Detours & Ping-Pongs ---
    for i in range(n_seg):
        if i in anom_segment_ids:
            continue

        seg_A = segments.iloc[i]

        for j in range(1, max_lookahead_segments + 1):
            target_idx = i + j + 1
            if target_idx >= n_seg:
                break

            seg_A_prime = segments.iloc[target_idx]

            detour_duration = (
                seg_A_prime["start_time"] - seg_A["end_time"]
            ).total_seconds()
            if detour_duration > max_detour_duration_sec:
                break

            same_loc = seg_A[loc_col] == seg_A_prime[loc_col]
            close_loc, _ = is_within_cell_overlap_arc(
                seg_A,
                seg_A_prime,
                overlap_factor=overlap_factor,
                backlobe_factor=backlobe_factor,
            )

            if same_loc or close_loc:
                intermediate_indices = list(range(i + 1, target_idx))

                is_deviation = False
                for mid_k in intermediate_indices:
                    mid_seg = segments.iloc[mid_k]
                    # Fixed: Pass Series objects to match function signature
                    within_A, _ = is_within_cell_overlap_arc(
                        seg_A,
                        mid_seg,
                        overlap_factor=overlap_factor,
                        backlobe_factor=backlobe_factor,
                    )
                    if not within_A:
                        is_deviation = True
                        break

                if is_deviation:
                    for mid_k in intermediate_indices:
                        anom_segment_ids.add(mid_k)
                    break

    # --- PASS 2: Detect Isolated Speed Spikes ---
    active_seg_indices = [
        idx for idx in range(n_seg) if idx not in anom_segment_ids
    ]

    for k in range(1, len(active_seg_indices) - 1):
        idx_A, idx_B, idx_C = (
            active_seg_indices[k - 1],
            active_seg_indices[k],
            active_seg_indices[k + 1],
        )

        seg_A, seg_B, seg_C = (
            segments.iloc[idx_A],
            segments.iloc[idx_B],
            segments.iloc[idx_C],
        )

        dist_AB = calculate_min_travel_distance(
            seg_A, seg_B, backlobe_factor=backlobe_factor
        )
        dist_BC = calculate_min_travel_distance(
            seg_B, seg_C, backlobe_factor=backlobe_factor
        )
        dist_AC = calculate_min_travel_distance(
            seg_A, seg_C, backlobe_factor=backlobe_factor
        )

        dt_AB = max(1.0, (seg_B["start_time"] - seg_A["end_time"]).total_seconds())
        dt_BC = max(1.0, (seg_C["start_time"] - seg_B["end_time"]).total_seconds())
        dt_AC = max(1.0, (seg_C["start_time"] - seg_A["end_time"]).total_seconds())

        speed_AB, speed_BC, speed_AC = (
            dist_AB / dt_AB,
            dist_BC / dt_BC,
            dist_AC / dt_AC,
        )

        if (
            speed_AB > max_speed_m_s or speed_BC > max_speed_m_s
        ) and speed_AC <= max_speed_m_s:
            anom_segment_ids.add(idx_B)

    # --- MAP BACK TO ORIGINAL RECORDS ---
    df["is_anomaly"] = False

    for seg_idx in anom_segment_ids:
        rec_indices = segments.iloc[seg_idx]["record_indices"]
        df.loc[rec_indices, "is_anomaly"] = True

    df = df.drop(
        columns=["loc_change", "segment_id", "timestamp_dt"]
    )
    return df

if __name__ == "__main__":
    df_labeled = detect_trajectory_anomalies(pd.read_csv("data-original.csv"))
    print("Detected anomalies:", df_labeled["is_anomaly"].sum())
    df_labeled.to_csv("data-labeled.csv", index=False)