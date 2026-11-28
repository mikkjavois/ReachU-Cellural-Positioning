import pandas as pd
import numpy as np

def haversine_vectorized(lat1, lon1, lat2, lon2):
    """Calculate the great-circle distance in meters between two lat/lon coordinates."""
    R = 6371000.0  # Earth radius in meters
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    )
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def is_within_cell_overlap(
    lat1, lon1, r1, lat2, lon2, r2, overlap_factor=2.0
):
    """Checks if two cell locations are within expected measurement error overlap.

    Default boundary: (outer_radius_1 + outer_radius_2) * overlap_factor
    """
    dist = haversine_vectorized(lat1, lon1, lat2, lon2)
    r1_val = r1 if pd.notnull(r1) and r1 > 0 else 500
    r2_val = r2 if pd.notnull(r2) and r2 > 0 else 500
    allowed_dist = (r1_val + r2_val) * overlap_factor
    return dist <= allowed_dist, dist

def collapse_records_to_segments(df, loc_col="eci_nci"):
    """Collapses consecutive records sharing the same cell/location into segments."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["loc_change"] = (df[loc_col] != df[loc_col].shift()).astype(int)
    df["segment_id"] = df["loc_change"].cumsum()

    segments = (
        df.groupby("segment_id")
        .agg(
            eci_nci=(loc_col, "first"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            outer_radius=("outer_radius", "first"),
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            record_indices=("step", lambda x: list(x.index)),
            record_count=("step", "count"),
        )
        .reset_index()
    )

    return df, segments

def detect_trajectory_anomalies(
    df: pd.DataFrame,
    loc_col="eci_nci", # tower identifier
    max_lookahead_segments=5,
    max_detour_duration_sec=300, # duration for poing-pong pattern to be considered an anomality
    max_speed_m_s=50.0, # ~180 km/h (50 m/s) threshold for physical jumps
    overlap_factor=2.0, # multiplier to tower radii to be within normal distance 
):
    """Detects ping-pongs, multi-record detours, and speed spikes.

    Labels records that should be removed.
    """
    df, segments = collapse_records_to_segments(df, loc_col=loc_col)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    segments["start_time_dt"] = pd.to_datetime(segments["start_time"])
    segments["end_time_dt"] = pd.to_datetime(segments["end_time"])

    anom_segment_ids = set()
    n_seg = len(segments)

    # --- PASS 1: Detect Detours & Ping-Pongs (Patterns 1, 2, 3, 4, 5, 6) ---
    # Look for sequences: A -> B1 -> ... -> Bn -> A' where A and A' are identical or overlapping
    for i in range(n_seg):
        if i in anom_segment_ids:
            continue

        seg_A = segments.iloc[i]

        for j in range(1, max_lookahead_segments + 1):
            target_idx = i + j + 1
            if target_idx >= n_seg:
                break

            seg_A_prime = segments.iloc[target_idx]

            # Enforce max duration for a temporary detour loop
            detour_duration = (
                seg_A_prime["start_time_dt"] - seg_A["end_time_dt"]
            ).total_seconds()
            if detour_duration > max_detour_duration_sec:
                break

            # Check if start (A) and return (A') are spatially equivalent
            same_loc = seg_A[loc_col] == seg_A_prime[loc_col]
            close_loc, _ = is_within_cell_overlap(
                seg_A["latitude"],
                seg_A["longitude"],
                seg_A["outer_radius"],
                seg_A_prime["latitude"],
                seg_A_prime["longitude"],
                seg_A_prime["outer_radius"],
                overlap_factor=overlap_factor,
            )

            if same_loc or close_loc:
                intermediate_indices = list(range(i + 1, target_idx))

                # Check if intermediate segments jump outside cell overlap bounds
                is_deviation = False
                for mid_k in intermediate_indices:
                    mid_seg = segments.iloc[mid_k]
                    within_A, _ = is_within_cell_overlap(
                        seg_A["latitude"],
                        seg_A["longitude"],
                        seg_A["outer_radius"],
                        mid_seg["latitude"],
                        mid_seg["longitude"],
                        mid_seg["outer_radius"],
                        overlap_factor=overlap_factor,
                    )
                    if not within_A:
                        is_deviation = True
                        break

                if is_deviation:
                    for mid_k in intermediate_indices:
                        anom_segment_ids.add(mid_k)
                    break

    # --- PASS 2: Detect Isolated Speed Spikes (Patterns 7 & 8) ---
    # Look for A -> B -> C where speeds AB or BC exceed max physical speed, but AC is valid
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

        dist_AB = haversine_vectorized(
            seg_A["latitude"],
            seg_A["longitude"],
            seg_B["latitude"],
            seg_B["longitude"],
        )
        dist_BC = haversine_vectorized(
            seg_B["latitude"],
            seg_B["longitude"],
            seg_C["latitude"],
            seg_C["longitude"],
        )
        dist_AC = haversine_vectorized(
            seg_A["latitude"],
            seg_A["longitude"],
            seg_C["latitude"],
            seg_C["longitude"],
        )

        dt_AB = max(
            0.1,
            (seg_B["start_time_dt"] - seg_A["end_time_dt"]).total_seconds(),
        )
        dt_BC = max(
            0.1,
            (seg_C["start_time_dt"] - seg_B["end_time_dt"]).total_seconds(),
        )
        dt_AC = max(
            0.1,
            (seg_C["start_time_dt"] - seg_A["end_time_dt"]).total_seconds(),
        )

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

    # Cleanup temporary helper columns
    df.drop(
        columns=["loc_change", "segment_id", "timestamp_dt"], inplace=True
    )

    return df

if __name__ == "__main__":
    df_labeled = detect_trajectory_anomalies(pd.read_csv("data-original.csv"))
    print(df_labeled[df_labeled["is_anomaly"]].count())