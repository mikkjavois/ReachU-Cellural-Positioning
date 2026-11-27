import argparse
import math
from dataclasses import dataclass
from pathlib import Path
import pandas as pd


@dataclass(frozen=True)
class Thresholds:
    anchor_radius: float = 1_000.0   # Max distance between start/end anchors (meters)
    min_excursion: float = 2_000.0   # Min jump distance from anchors / trajectory (meters)
    cluster_radius: float = 1_500.0  # Max spread among excursion points (meters)
    max_duration: float = 300.0      # Max total excursion duration (seconds)


@dataclass
class LocationRun:
    lat: float
    lon: float
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    row_indices: list[int]


def haversine(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Calculate distance in meters between two (latitude, longitude) coordinates."""
    R = 6_371_008.8
    lat1, lon1 = map(math.radians, p1)
    lat2, lon2 = map(math.radians, p2)
    dlat, dlon = lat2 - lat1, lon2 - lon1

    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    return 2 * R * math.asin(math.sqrt(min(1.0, a)))


def build_location_runs(group_df: pd.DataFrame) -> list[LocationRun]:
    """Collapse contiguous rows with identical coordinates into high-level location runs."""
    if group_df.empty:
        return []

    # Assign a new run ID whenever latitude or longitude changes
    coord_changed = (group_df['latitude'] != group_df['latitude'].shift()) | (
        group_df['longitude'] != group_df['longitude'].shift()
    )
    run_ids = coord_changed.cumsum()

    runs = []
    for _, run_df in group_df.groupby(run_ids, sort=False):
        first_row = run_df.iloc[0]
        runs.append(
            LocationRun(
                lat=float(first_row['latitude']),
                lon=float(first_row['longitude']),
                start_time=run_df['timestamp'].min(),
                end_time=run_df['timestamp'].max(),
                row_indices=run_df.index.tolist(),
            )
        )
    return runs


def classify_excursion(
    left: LocationRun,
    middle: list[LocationRun],
    right: LocationRun,
    t: Thresholds,
    max_speed_kmh: float = 160.0
) -> str | None:
    """Classify whether middle location runs represent a spatial excursion anomaly."""
    middle_locs = [(r.lat, r.lon) for r in middle]
    left_loc, right_loc = (left.lat, left.lon), (right.lat, right.lon)

    # 1. Calculate total path distance (A1 -> B1 -> ... -> Bn -> A2)
    path = [left_loc] + middle_locs + [right_loc]
    total_path_dist_m = sum(
        haversine(path[k], path[k + 1]) for k in range(len(path) - 1)
    )

    # 2. Calculate elapsed duration across the excursion
    excursion_duration_sec = (middle[-1].end_time - middle[0].start_time).total_seconds()
    if excursion_duration_sec <= 0:
        excursion_duration_sec = 1.0  # Avoid division by zero for instant events

    # 3. Calculate apparent speed during the hop (meters/sec -> km/h)
    speed_kmh = (total_path_dist_m / excursion_duration_sec) * 3.6

    # 4. FLAG ANOMALY: If required speed is physically impossible for a vehicle
    if speed_kmh > max_speed_kmh:
        if len(middle) > 1:
            return "multi_location_excursion"
        return "ping_pong"

    # 1. Check if excursion points stay within a compact cluster
    center = middle_locs[0]
    if any(haversine(center, loc) > t.cluster_radius for loc in middle_locs[1:]):
        return None

    anchor_dist = haversine(left_loc, right_loc)

    # 2. Check ping-pong return pattern (jumps away from anchors and returns near start)
    is_far_from_anchors = all(
        min(haversine(loc, left_loc), haversine(loc, right_loc)) >= t.min_excursion
        for loc in middle_locs
    )
    is_near_return = (anchor_dist <= t.anchor_radius) and is_far_from_anchors

    # 3. Check detour pattern (path length through excursion exceeds direct anchor distance)
    path = [left_loc] + middle_locs + [right_loc]
    detour_dist = sum(
        haversine(path[k], path[k + 1]) for k in range(len(path) - 1)
    ) - anchor_dist
    is_detour = detour_dist >= t.min_excursion

    if not (is_near_return or is_detour):
        return None

    # 4. Map to specific pattern name
    if len(middle) > 1:
        return "multi_location_excursion"
    if len(middle[0].row_indices) > 1:
        return "repeated_ping_pong"
    if anchor_dist > t.anchor_radius:
        return "spatial_detour"
    return "ping_pong"


def find_anomalies_in_runs(
    runs: list[LocationRun], thresholds: Thresholds
) -> list[tuple[list[int], str]]:
    """Scan runs with a sliding anchor window to find excursion start/end boundaries."""
    anomalies = []
    i = 0
    while i < len(runs) - 2:
        left = runs[i]
        matched = False

        for j in range(i + 2, len(runs)):
            right = runs[j]
            elapsed = (right.start_time - left.end_time).total_seconds()
            if elapsed > thresholds.max_duration:
                break

            middle = runs[i + 1 : j]
            pattern = classify_excursion(left, middle, right, thresholds)
            if pattern:
                anomaly_indices = [idx for r in middle for idx in r.row_indices]
                anomalies.append((anomaly_indices, pattern))
                i = j  # Jump past the flagged excursion
                matched = True
                break

        if not matched:
            i += 1

    return anomalies


def label_anomalies(data: pd.DataFrame, thresholds: Thresholds) -> pd.DataFrame:
    """Process dataset and append `anomaly_label` and `anomaly_pattern` columns."""
    df = data.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='raise')
    df['anomaly_label'] = 'normal'
    df['anomaly_pattern'] = ''

    group_col = 'rat_id' if 'rat_id' in df.columns else None
    groups = df.groupby(group_col, sort=False) if group_col else [(None, df)]

    for _, group in groups:
        sorted_group = group.sort_values('timestamp', kind='stable')
        runs = build_location_runs(sorted_group)
        anomalies = find_anomalies_in_runs(runs, thresholds)

        for indices, pattern in anomalies:
            df.loc[indices, 'anomaly_label'] = 'anomaly'
            df.loc[indices, 'anomaly_pattern'] = pattern

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect short spatial location excursions in GPS trajectory data."
    )
    defaults = Thresholds()
    parser.add_argument("--input", type=Path, default="data-one-per-second.csv")
    parser.add_argument("--output", type=Path, default="data-one-per-second-labeled.csv")
    parser.add_argument("--anchor-radius-m", type=float, default=defaults.anchor_radius)
    parser.add_argument("--min-excursion-m", type=float, default=defaults.min_excursion)
    parser.add_argument("--cluster-radius-m", type=float, default=defaults.cluster_radius)
    parser.add_argument("--max-excursion-seconds", type=float, default=defaults.max_duration)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    thresholds = Thresholds(
        anchor_radius=args.anchor_radius_m,
        min_excursion=args.min_excursion_m,
        cluster_radius=args.cluster_radius_m,
        max_duration=args.max_excursion_seconds,
    )
    df = pd.read_csv(args.input)
    labeled_df = label_anomalies(df, thresholds)
    labeled_df.to_csv(args.output, index=False)

    anomaly_count = int(labeled_df['anomaly_label'].eq('anomaly').sum())
    print(f"Successfully labeled {anomaly_count} anomalous rows -> {args.output}")


if __name__ == "__main__":
    main()