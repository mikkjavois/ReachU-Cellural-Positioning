# streamlit run map_app.py [-- --csv data-labeled.csv]

import argparse
import hashlib
import math
from pathlib import Path
import sys

import pandas as pd
import pydeck as pdk
import streamlit as st


DEFAULT_DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "data-labeled.csv"

REQUIRED_COLUMNS = {
    "timestamp",
    "rat_id",
    "network",
    "eci_nci",
    "latitude",
    "longitude",
    "geometry_type",
    "start_angle",
    "end_angle",
    "outer_radius",
    "inner_radius",
    "is_anomaly",
}
EARTH_RADIUS_METERS = 6_371_008.8
ANOMALY_REASON_COLORS = {
    "detour_or_ping_pong": [255, 55, 75],
    "isolated_speed_spike": [0, 210, 190],
}
ANOMALY_REASON_LABELS = {
    "detour_or_ping_pong": "Detour or ping-pong",
    "isolated_speed_spike": "Isolated speed spike",
}
RAT_COLORS = [
    [35, 122, 200],
    [174, 76, 166],
    [42, 150, 104],
    [220, 126, 35],
]


def normalized_anomaly_reason(reason: object) -> str:
    if pd.isna(reason) or not str(reason).strip():
        return "unspecified"
    return str(reason).strip()


def anomaly_reason_label(reason: object) -> str:
    normalized_reason = normalized_anomaly_reason(reason)
    return ANOMALY_REASON_LABELS.get(
        normalized_reason, normalized_reason.replace("_", " ").capitalize()
    )


def anomaly_reason_color(reason: object, alpha: int = 255) -> list[int]:
    normalized_reason = normalized_anomaly_reason(reason)
    color = ANOMALY_REASON_COLORS.get(normalized_reason, [255, 55, 75])
    return [*color, alpha]


MANUAL_ANOMALY_COLUMNS = [
    "hop_id",
    "rat_id",
    "timestamp",
    "from_site",
    "to_site",
    "distance_km",
    "marked_at_utc",
]


@st.cache_data
def load_data(data_file: Path) -> pd.DataFrame:
    data = pd.read_csv(data_file)
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing_columns))}")

    anomaly_values = data["is_anomaly"].astype("string").str.strip().str.casefold()
    if not anomaly_values.isin({"true", "false"}).all():
        raise ValueError("CSV column 'is_anomaly' must contain only true or false values.")
    data["is_anomaly"] = anomaly_values.eq("true")

    if "anomaly_reason" not in data:
        data["anomaly_reason"] = pd.Series(pd.NA, index=data.index, dtype="string")
    data["anomaly_reason"] = data["anomaly_reason"].astype("string").str.strip()
    missing_reasons = data["anomaly_reason"].isna() | data["anomaly_reason"].eq("")
    data.loc[data["is_anomaly"] & missing_reasons, "anomaly_reason"] = "unspecified"
    data.loc[~data["is_anomaly"], "anomaly_reason"] = ""

    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    numeric_columns = [
        "latitude",
        "longitude",
        "start_angle",
        "end_angle",
        "outer_radius",
        "inner_radius",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="raise")

    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("CSV contains missing values in required map columns.")

    data["tower_key"] = data["network"].astype(str) + ":" + data["eci_nci"].astype(str)
    data["rat_label"] = data["rat_id"].astype(str)
    return data


def load_manual_anomalies(anomalies_file: Path) -> pd.DataFrame:
    if not anomalies_file.exists():
        return pd.DataFrame(columns=MANUAL_ANOMALY_COLUMNS)

    anomalies = pd.read_csv(anomalies_file, dtype={"hop_id": str, "rat_id": str})
    missing_columns = set(MANUAL_ANOMALY_COLUMNS).difference(anomalies.columns)
    if missing_columns:
        raise ValueError(
            f"Manual anomaly file is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    return anomalies[MANUAL_ANOMALY_COLUMNS].drop_duplicates("hop_id", keep="last")


def save_manual_anomalies(
    anomalies_file: Path,
    anomalies: pd.DataFrame,
    hops: pd.DataFrame,
    marked_hop_ids: set[str],
) -> pd.DataFrame:
    visible_hop_ids = set(hops["hop_id"].astype(str))
    marked_hop_ids = marked_hop_ids.intersection(visible_hop_ids)
    updated = anomalies.loc[
        ~anomalies["hop_id"].astype(str).isin(visible_hop_ids)
    ].copy()
    marked_hops = hops.loc[hops["hop_id"].astype(str).isin(marked_hop_ids)]
    if not marked_hops.empty:
        marked_at = pd.Timestamp.now(tz="UTC").isoformat()
        updated = pd.concat(
            [
                updated,
                pd.DataFrame(
                    [
                        {
                            "hop_id": str(hop.hop_id),
                            "rat_id": str(hop.rat_id),
                            "timestamp": pd.Timestamp(hop.timestamp).isoformat(),
                            "from_site": hop.from_site,
                            "to_site": hop.to_site,
                            "distance_km": float(hop.distance_meters) / 1000,
                            "marked_at_utc": marked_at,
                        }
                        for hop in marked_hops.itertuples(index=False)
                    ]
                ),
            ],
            ignore_index=True,
        )
    updated.to_csv(anomalies_file, index=False)
    return updated[MANUAL_ANOMALY_COLUMNS]


def destination(latitude: float, longitude: float, bearing: float, distance: float) -> list[float]:
    angular_distance = distance / EARTH_RADIUS_METERS
    bearing_radians = math.radians(bearing)
    latitude_radians = math.radians(latitude)
    longitude_radians = math.radians(longitude)

    destination_latitude = math.asin(
        math.sin(latitude_radians) * math.cos(angular_distance)
        + math.cos(latitude_radians) * math.sin(angular_distance) * math.cos(bearing_radians)
    )
    destination_longitude = longitude_radians + math.atan2(
        math.sin(bearing_radians) * math.sin(angular_distance) * math.cos(latitude_radians),
        math.cos(angular_distance) - math.sin(latitude_radians) * math.sin(destination_latitude),
    )
    longitude_degrees = (math.degrees(destination_longitude) + 540) % 360 - 180
    return [longitude_degrees, math.degrees(destination_latitude)]


def make_coverage_polygon(row: pd.Series) -> list[list[float]]:
    latitude = float(row["latitude"])
    longitude = float(row["longitude"])
    outer_radius = float(row["outer_radius"])
    inner_radius = float(row["inner_radius"])
    center = [longitude, latitude]

    if str(row["geometry_type"]).upper() == "CIRCLE":
        bearings = [360 * index / 48 for index in range(48)]
        return [destination(latitude, longitude, bearing, outer_radius) for bearing in bearings]

    raw_span = float(row["end_angle"]) - float(row["start_angle"])
    span = 360.0 if abs(raw_span) >= 360.0 else raw_span % 360.0
    segment_count = max(1, math.ceil(span / 5))
    bearings = [
        float(row["start_angle"]) + span * index / segment_count
        for index in range(segment_count + 1)
    ]
    outer_arc = [destination(latitude, longitude, bearing, outer_radius) for bearing in bearings]

    if inner_radius <= 0:
        return [center, *outer_arc]

    inner_arc = [
        destination(latitude, longitude, bearing, inner_radius)
        for bearing in reversed(bearings)
    ]
    return [*outer_arc, *inner_arc]


def haversine_distance_meters(first: list[float], second: list[float]) -> float:
    longitude_1, latitude_1 = map(math.radians, first)
    longitude_2, latitude_2 = map(math.radians, second)
    latitude_delta = latitude_2 - latitude_1
    longitude_delta = longitude_2 - longitude_1
    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(latitude_1) * math.cos(latitude_2) * math.sin(longitude_delta / 2) ** 2
    )
    return 2 * EARTH_RADIUS_METERS * math.asin(min(1.0, math.sqrt(haversine)))


def build_site_timeline(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    site_entries = []
    hops = []
    rat_ids = sorted(events["rat_label"].unique())

    for rat_index, rat_id in enumerate(rat_ids):
        rat_events = events.loc[events["rat_label"] == rat_id].sort_values(
            "timestamp", kind="stable"
        )
        rat_events = rat_events.drop_duplicates(
            ["timestamp", "latitude", "longitude"], keep="first"
        )
        new_site = rat_events["latitude"].ne(rat_events["latitude"].shift()) | rat_events[
            "longitude"
        ].ne(rat_events["longitude"].shift())
        transitions = rat_events.loc[new_site].reset_index(drop=True)
        color = RAT_COLORS[rat_index % len(RAT_COLORS)]

        for index, current in transitions.iterrows():
            label = f"{current['network']} / {current['eci_nci']}"
            site_entries.append(
                {
                    "timestamp": current["timestamp"],
                    "rat_id": rat_id,
                    "latitude": float(current["latitude"]),
                    "longitude": float(current["longitude"]),
                    "cell_label": label,
                    "is_anomaly": bool(current["is_anomaly"]),
                    "anomaly_reason": current["anomaly_reason"],
                    "color": color,
                }
            )
            if index == 0:
                continue

            previous = transitions.iloc[index - 1]
            next_timestamp = (
                transitions.iloc[index + 1]["timestamp"]
                if index + 1 < len(transitions)
                else pd.NaT
            )
            from_position = [float(previous["longitude"]), float(previous["latitude"])]
            to_position = [float(current["longitude"]), float(current["latitude"])]
            hop_identity = "\0".join(
                [
                    str(rat_id),
                    pd.Timestamp(current["timestamp"]).isoformat(),
                    str(previous["network"]),
                    str(previous["eci_nci"]),
                    str(current["network"]),
                    str(current["eci_nci"]),
                ]
            )
            hops.append(
                {
                    "hop_id": hashlib.sha256(hop_identity.encode("utf-8")).hexdigest(),
                    "timestamp": current["timestamp"],
                    "next_timestamp": next_timestamp,
                    "rat_id": rat_id,
                    "from_site": f"{previous['network']} / {previous['eci_nci']}",
                    "to_site": label,
                    "from_position": from_position,
                    "to_position": to_position,
                    "distance_meters": haversine_distance_meters(
                        from_position, to_position
                    ),
                    "is_anomaly": bool(current["is_anomaly"]),
                    "anomaly_reason": current["anomaly_reason"],
                    "color": color,
                }
            )

    site_timeline = pd.DataFrame(
        site_entries,
        columns=[
            "timestamp",
            "rat_id",
            "latitude",
            "longitude",
            "cell_label",
            "is_anomaly",
            "anomaly_reason",
            "color",
        ],
    )
    hop_timeline = pd.DataFrame(
        hops,
        columns=[
            "hop_id",
            "timestamp",
            "next_timestamp",
            "rat_id",
            "from_site",
            "to_site",
            "from_position",
            "to_position",
            "distance_meters",
            "is_anomaly",
            "anomaly_reason",
            "color",
        ],
    )
    site_timeline["timestamp"] = pd.to_datetime(site_timeline["timestamp"], utc=True)
    hop_timeline["timestamp"] = pd.to_datetime(hop_timeline["timestamp"], utc=True)
    hop_timeline["next_timestamp"] = pd.to_datetime(
        hop_timeline["next_timestamp"], utc=True
    )
    return site_timeline, hop_timeline


def map_zoom(towers: pd.DataFrame) -> float:
    latitude_span = float(towers["latitude"].max() - towers["latitude"].min())
    longitude_span = float(towers["longitude"].max() - towers["longitude"].min())
    span = max(latitude_span, longitude_span, 0.01)
    return max(2.0, min(13.0, math.log2(360 / span) - 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Display tower-site hops from a CSV file.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATA_FILE,
        help="CSV file to read (default: data-labeled.csv)",
    )
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


def main() -> None:
    data_file = parse_args().csv
    st.set_page_config(page_title="Animated Tower-Site Hops", layout="wide")
    st.title("Animated tower-site hops")
    st.caption(
        "Coordinates mark fixed tower sites, not the device. The animated line is the observed "
        "site sequence, not a GPS trajectory. Coverage ranges are interpreted as meters and "
        "sector angles as degrees clockwise from north. The CARTO basemap is online; CSV data stays local."
    )

    try:
        data = load_data(data_file)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load {data_file.name}: {error}")
        st.stop()

    anomalies_file = data_file.with_name(f"{data_file.stem}-manual-anomalies.csv")
    try:
        manual_anomalies = load_manual_anomalies(anomalies_file)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load {anomalies_file.name}: {error}")
        st.stop()

    if data.empty:
        st.info(f"No observations found in {data_file.name}.")
        st.stop()

    with st.sidebar:
        st.header("Filters")
        show_anomalies = st.toggle("Show labeled anomalies in red", value=False)
        map_data = data if show_anomalies else data.loc[~data["is_anomaly"]].copy()
        if map_data.empty:
            st.info("No non-anomalous observations are available to display.")
            st.stop()

        rat_options = sorted(map_data["rat_label"].unique())
        selected_rat_ids = st.multiselect("RAT ID", rat_options, default=rat_options)
        network_options = sorted(map_data["network"].astype(str).unique())
        selected_networks = st.multiselect(
            "Network", network_options, default=network_options
        )
        show_coverage = st.checkbox("Show coverage ranges", value=True)
        show_site_sequence = st.checkbox("Show animated hop trail", value=True)

    filtered = map_data.loc[
        map_data["rat_label"].isin(selected_rat_ids)
        & map_data["network"].astype(str).isin(selected_networks)
    ].copy()
    if filtered.empty:
        st.info("Select at least one RAT ID and network with observations.")
        st.stop()

    origin = filtered["timestamp"].min()
    filtered["elapsed_hours"] = (
        filtered["timestamp"] - origin
    ).dt.total_seconds() / 3600
    max_hours = max(float(filtered["elapsed_hours"].max()), 0.25)
    step = min(1 / 60, max_hours)

    with st.sidebar:
        time_window = st.slider(
            "Elapsed time from first observation (hours, UTC)",
            min_value=0.0,
            max_value=max_hours,
            value=(0.0, max_hours),
            step=step,
            format="%.2f",
        )

    window_start = origin + pd.to_timedelta(time_window[0], unit="h")
    window_end = origin + pd.to_timedelta(time_window[1], unit="h")
    events = filtered.loc[filtered["timestamp"].between(window_start, window_end)].copy()
    site_timeline, all_hops = build_site_timeline(filtered)
    window_hops = all_hops.loc[
        all_hops["timestamp"].between(window_start, window_end)
    ].copy()

    tower_columns = [
        "tower_key",
        "network",
        "eci_nci",
        "latitude",
        "longitude",
        "geometry_type",
        "outer_radius",
        "inner_radius",
        "start_angle",
        "end_angle",
    ]
    cells = filtered[tower_columns].drop_duplicates("tower_key").copy()
    cell_counts = events["tower_key"].value_counts().to_dict()
    cells["events_in_window"] = cells["tower_key"].map(cell_counts).fillna(0).astype(int)
    anomaly_counts = (
        events.loc[events["is_anomaly"], "tower_key"].value_counts().to_dict()
    )
    cells["anomalies_in_window"] = (
        cells["tower_key"].map(anomaly_counts).fillna(0).astype(int)
    )
    reason_counts = (
        events.loc[events["is_anomaly"]]
        .groupby(["tower_key", "anomaly_reason"])
        .size()
        .unstack(fill_value=0)
    )
    reason_count_columns = {}
    for reason in reason_counts.columns:
        count_column = f"reason_count_{reason}"
        cells[count_column] = (
            cells["tower_key"].map(reason_counts[reason]).fillna(0).astype(int)
        )
        reason_count_columns[reason] = count_column
    if reason_count_columns:
        reason_columns = list(reason_count_columns.values())
        column_reasons = {column: reason for reason, column in reason_count_columns.items()}
        cells["anomaly_reason"] = cells[reason_columns].idxmax(axis=1).map(column_reasons)
        cells.loc[cells["anomalies_in_window"].eq(0), "anomaly_reason"] = ""
    else:
        cells["anomaly_reason"] = ""
    cells["label"] = cells["network"].astype(str) + " / " + cells["eci_nci"].astype(str)
    cells["details"] = cells.apply(
        lambda row: (
            f"{row['geometry_type']}; range {row['outer_radius']} m; "
            f"angles {row['start_angle']}°–{row['end_angle']}°"
        ),
        axis=1,
    )
    sectors = cells.copy()
    sectors["polygon"] = sectors.apply(make_coverage_polygon, axis=1)

    sites = (
        cells.groupby(["latitude", "longitude"], as_index=False)
        .agg(
            cell_count=("tower_key", "nunique"),
            cell_ids=("tower_key", lambda values: ", ".join(sorted(set(values)))),
            events_in_window=("events_in_window", "sum"),
            anomalies_in_window=("anomalies_in_window", "sum"),
        )
    )
    if reason_count_columns:
        site_reason_counts = cells.groupby(
            ["latitude", "longitude"], as_index=False
        )[reason_columns].sum()
        sites = sites.merge(
            site_reason_counts, on=["latitude", "longitude"], how="left"
        )
        sites["anomaly_reason"] = (
            sites[reason_columns].idxmax(axis=1).map(column_reasons)
        )
        sites.loc[sites["anomalies_in_window"].eq(0), "anomaly_reason"] = ""
    else:
        sites["anomaly_reason"] = ""
    sites["color"] = sites.apply(
        lambda row: (
            anomaly_reason_color(row["anomaly_reason"], 220)
            if row["anomalies_in_window"]
            else [95, 117, 139, 150]
        ),
        axis=1,
    )
    sites["label"] = sites.apply(
        lambda row: (
            f"Tower site; {anomaly_reason_label(row['anomaly_reason'])}"
            if row["anomalies_in_window"]
            else "Tower site"
        ),
        axis=1,
    )
    sites["anomaly_reason_details"] = sites.apply(
        lambda row: ", ".join(
            f"{anomaly_reason_label(reason)}: {int(row[column])}"
            for reason, column in reason_count_columns.items()
            if row[column] > 0
        )
        or "none",
        axis=1,
    )
    sites["details"] = sites.apply(
        lambda row: (
            f"{row['cell_count']} cell IDs: {row['cell_ids']}; "
            f"{row['events_in_window']} observations in selected interval; "
            f"{row['anomalies_in_window']} labeled anomalies; "
            f"reasons: {row['anomaly_reason_details']}"
        ),
        axis=1,
    )
    site_summary = pd.DataFrame({"RAT ID": selected_rat_ids})
    if window_hops.empty:
        site_summary["Site changes"] = 0
        site_summary["Site-to-site distance (km)"] = 0.0
    else:
        per_rat_summary = (
            window_hops.groupby("rat_id", as_index=False)
            .agg(
                **{
                    "Site changes": ("rat_id", "size"),
                    "Site-to-site distance (km)": (
                        "distance_meters",
                        lambda distances: distances.sum() / 1000,
                    ),
                }
            )
        )
        site_summary = site_summary.merge(
            per_rat_summary, left_on="RAT ID", right_on="rat_id", how="left"
        ).drop(columns="rat_id")
        site_summary["Site changes"] = site_summary["Site changes"].fillna(0).astype(int)
        site_summary["Site-to-site distance (km)"] = site_summary[
            "Site-to-site distance (km)"
        ].fillna(0.0)

    color_by_rat = {
        rat_id: RAT_COLORS[index % len(RAT_COLORS)]
        for index, rat_id in enumerate(sorted(selected_rat_ids))
    }
    site_summary["Line color"] = site_summary["RAT ID"].map(
        lambda rat_id: "#{:02x}{:02x}{:02x}".format(*color_by_rat[rat_id])
    )
    total_site_changes = int(site_summary["Site changes"].sum())
    total_distance = float(site_summary["Site-to-site distance (km)"].sum())
    manual_anomaly_ids = set(manual_anomalies["hop_id"].astype(str))

    metric_columns = st.columns(4)
    metric_columns[0].metric("Events in window", f"{len(events):,}")
    metric_columns[1].metric(
        "Tower sites observed",
        f"{events[['latitude', 'longitude']].drop_duplicates().shape[0]:,}",
    )
    metric_columns[2].metric("Site changes in window", f"{total_site_changes:,}")
    metric_columns[3].metric("Observed site-to-site distance", f"{total_distance:,.1f} km")

    st.caption(
        f"Analysis interval: {window_start:%Y-%m-%d %H:%M} to "
        f"{window_end:%Y-%m-%d %H:%M} UTC. "
        "Use the sidebar interval to focus playback on a shorter period."
    )
    if show_anomalies:
        st.caption(
            "Anomaly colors: red = detour or ping-pong; teal = isolated speed spike. "
            "Tower sites use the most common reason, with all reason counts in the tooltip."
        )

    window_start_seconds = float(time_window[0] * 3600)
    window_end_seconds = max(window_start_seconds + 0.000001, float(time_window[1] * 3600))
    hop_offsets_seconds = sorted(
        set(
            (int(timestamp.value) - int(origin.value)) / 1_000_000_000
            for timestamp in window_hops["timestamp"]
        )
    )
    playback_start_seconds = (
        hop_offsets_seconds[0] if hop_offsets_seconds else window_start_seconds
    )
    animation_signature = (
        tuple(sorted(selected_rat_ids)),
        tuple(sorted(selected_networks)),
        int(origin.value),
        window_start_seconds,
        window_end_seconds,
    )
    if st.session_state.get("animation_signature") != animation_signature:
        st.session_state["animation_signature"] = animation_signature
        st.session_state["timeline_seconds"] = playback_start_seconds
        st.session_state["is_playing"] = False

    transport = st.columns([1, 1, 1, 1, 4])

    def toggle_playback() -> None:
        is_playing = st.session_state.get("is_playing", False)
        if not is_playing and st.session_state["timeline_seconds"] >= window_end_seconds:
            st.session_state["timeline_seconds"] = playback_start_seconds
        st.session_state["is_playing"] = not is_playing

    def restart_playback() -> None:
        st.session_state["timeline_seconds"] = playback_start_seconds
        st.session_state["is_playing"] = False

    def step_playhead(direction: int) -> None:
        current_seconds = st.session_state["timeline_seconds"]
        if direction > 0:
            target = next(
                (value for value in hop_offsets_seconds if value > current_seconds), None
            )
        else:
            target = next(
                (value for value in reversed(hop_offsets_seconds) if value < current_seconds),
                None,
            )
        if target is not None:
            st.session_state["timeline_seconds"] = target
        st.session_state["is_playing"] = False

    transport[0].button("Prev hop", on_click=step_playhead, args=(-1,))
    transport[1].button(
        "Pause" if st.session_state.get("is_playing") else "Play",
        on_click=toggle_playback,
    )
    transport[2].button("Next hop", on_click=step_playhead, args=(1,))
    transport[3].button("Restart", on_click=restart_playback)

    settings = st.columns([2, 2, 2])
    playback_speed = settings[0].select_slider(
        "Playback speed",
        options=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 60.0, 300.0, 500.0, 1000.0],
        value=1.0,
        format_func=lambda speed: f"{speed:g}x",
    )
    trail_lifetime_minutes = settings[1].select_slider(
        "Visible hop trail",
        options=[1, 5, 15, 30, 60, 180, 360, 1440],
        value=15,
        format_func=lambda minutes: f"{minutes} min" if minutes < 60 else f"{minutes // 60} h",
    )
    short_dwell_threshold = settings[2].number_input(
        "Flag dwell under (s)",
        min_value=0.0,
        max_value=3600.0,
        value=0.1,
        step=0.1,
        format="%.3f",
    )
    large_jump_threshold_km = st.sidebar.number_input(
        "Flag hop over (km)", min_value=0.0, max_value=1000.0, value=50.0, step=10.0
    )

    @st.fragment(run_every="1s" if st.session_state.get("is_playing") else None)
    def render_animation() -> None:
        reached_end = False
        if st.session_state.get("is_playing"):
            next_second = st.session_state["timeline_seconds"] + playback_speed
            if next_second >= window_end_seconds:
                next_second = window_end_seconds
                st.session_state["is_playing"] = False
                reached_end = True
            st.session_state["timeline_seconds"] = next_second

        playhead_seconds = st.slider(
            "Timeline (elapsed seconds from first record)",
            min_value=window_start_seconds,
            max_value=window_end_seconds,
            step=0.000001,
            format="%.6f",
            key="timeline_seconds",
        )
        current_time = origin + pd.to_timedelta(playhead_seconds, unit="s")
        st.caption(
            f"Playhead: {current_time:%Y-%m-%d %H:%M:%S.%f} UTC "
            f"(speed {playback_speed:g}x; trail {trail_lifetime_minutes} min)"
        )

        timeline_so_far = site_timeline.loc[
            site_timeline["timestamp"] <= current_time
        ].sort_values("timestamp", kind="stable")
        current_sites = timeline_so_far.groupby("rat_id", sort=False).tail(1).copy()
        active_positions = set(
            zip(current_sites["latitude"], current_sites["longitude"])
        )
        anomalous_positions = {
            (site.latitude, site.longitude): site.anomaly_reason
            for site in current_sites.itertuples(index=False)
            if site.is_anomaly
        }

        def sector_color(row: pd.Series) -> list[int]:
            position = (row["latitude"], row["longitude"])
            if position in anomalous_positions:
                return anomaly_reason_color(anomalous_positions[position], 150)
            if position in active_positions:
                return [235, 82, 68, 105]
            return [78, 111, 145, 35]

        live_sectors = sectors.copy()
        live_sectors["color"] = live_sectors.apply(sector_color, axis=1)

        trail_start = current_time - pd.Timedelta(minutes=trail_lifetime_minutes)
        visible_hops = all_hops.loc[
            all_hops["timestamp"].between(trail_start, current_time)
        ].sort_values("timestamp", kind="stable")
        trail_segments = []
        for hop in visible_hops.itertuples(index=False):
            age_seconds = (current_time - hop.timestamp).total_seconds()
            alpha = max(24, int(230 * (1 - age_seconds / (trail_lifetime_minutes * 60))))
            dwell_seconds = None
            if pd.notna(hop.next_timestamp) and hop.next_timestamp <= current_time:
                dwell_seconds = (hop.next_timestamp - hop.timestamp).total_seconds()

            flags = []
            if dwell_seconds is not None and dwell_seconds < short_dwell_threshold:
                flags.append("Short dwell")
            if hop.distance_meters / 1000 > large_jump_threshold_km:
                flags.append("Long jump")
            if hop.is_anomaly:
                color = anomaly_reason_color(hop.anomaly_reason, alpha)
            elif hop.hop_id in manual_anomaly_ids:
                color = [190, 60, 220, alpha]
            elif "Short dwell" in flags and "Long jump" in flags:
                color = [255, 0, 180, alpha]
            elif "Short dwell" in flags:
                color = [255, 62, 50, alpha]
            elif "Long jump" in flags:
                color = [255, 174, 40, alpha]
            else:
                color = [*hop.color, alpha]

            dwell_label = (
                f"{dwell_seconds:.1f} s"
                if dwell_seconds is not None
                else "ongoing / not yet known"
            )
            flag_label = ", ".join(flags) if flags else "No threshold flag"
            if hop.is_anomaly:
                flag_label = f"{flag_label}; {anomaly_reason_label(hop.anomaly_reason)}"
            if hop.hop_id in manual_anomaly_ids:
                flag_label = f"{flag_label}; manually marked anomaly"
            hop_time = hop.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f UTC")
            trail_segments.append(
                {
                    "hop_id": hop.hop_id,
                    "path": [hop.from_position, hop.to_position],
                    "color": color,
                    "rat_id": hop.rat_id,
                    "timestamp": hop.timestamp.isoformat(),
                    "from_site": hop.from_site,
                    "to_site": hop.to_site,
                    "distance_meters": hop.distance_meters,
                    "label": f"RAT {hop.rat_id}: {hop.from_site} to {hop.to_site}",
                    "details": (
                        f"{hop_time}; {hop.distance_meters / 1000:.2f} km; "
                        f"age {age_seconds:.1f} s; dwell {dwell_label}; review: {flag_label}"
                    ),
                }
            )

        current_markers = []
        for site in current_sites.itertuples(index=False):
            details = (
                f"{site.cell_label}; last observed "
                f"{site.timestamp:%Y-%m-%d %H:%M:%S.%f} UTC"
            )
            if site.is_anomaly:
                details += f"; anomaly reason: {anomaly_reason_label(site.anomaly_reason)}"
            current_markers.append(
                {
                    "latitude": site.latitude,
                    "longitude": site.longitude,
                    "color": (
                        anomaly_reason_color(site.anomaly_reason)
                        if site.is_anomaly
                        else [*site.color, 255]
                    ),
                    "label": f"RAT {site.rat_id} current site",
                    "details": details,
                }
            )

        layers = []
        if show_coverage:
            layers.append(
                pdk.Layer(
                    "PolygonLayer",
                    id="coverage-sectors",
                    data=live_sectors,
                    get_polygon="polygon",
                    get_fill_color="color",
                    get_line_color=[62, 95, 125, 150],
                    get_line_width=1,
                    line_width_min_pixels=1,
                    filled=True,
                    stroked=True,
                    pickable=True,
                    auto_highlight=True,
                )
            )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="tower-sites",
                data=sites,
                get_position="[longitude, latitude]",
                get_fill_color="color",
                get_line_color=[35, 45, 55, 220],
                get_radius=90,
                radius_min_pixels=3,
                radius_max_pixels=12,
                line_width_min_pixels=1,
                stroked=True,
                filled=True,
                pickable=True,
                auto_highlight=True,
            )
        )
        if show_site_sequence:
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    id="handoff-trail",
                    data=trail_segments,
                    get_path="path",
                    get_color="color",
                    get_width=5,
                    width_min_pixels=3,
                    pickable=True,
                )
            )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="current-sites",
                data=current_markers,
                get_position="[longitude, latitude]",
                get_fill_color="color",
                get_line_color=[255, 255, 255, 255],
                get_radius=220,
                radius_min_pixels=8,
                radius_max_pixels=18,
                line_width_min_pixels=2,
                stroked=True,
                filled=True,
                pickable=True,
                auto_highlight=True,
            )
        )
        deck = pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=float(sites["latitude"].mean()),
                longitude=float(sites["longitude"].mean()),
                zoom=map_zoom(sites),
                pitch=0,
            ),
            map_style="dark",
            map_provider="carto",
            tooltip={
                "html": "<b>{label}</b><br/>{details}",
                "style": {"backgroundColor": "#1f2937", "color": "white"},
            },
        )
        st.pydeck_chart(
            deck,
            width="stretch",
            alt="Tower sites and handoff paths for the selected playback time",
        )

        recent_hops = all_hops.loc[all_hops["timestamp"] <= current_time].sort_values(
            "timestamp", ascending=False, kind="stable"
        ).head(25)
        hop_rows = []
        for hop in recent_hops.itertuples(index=False):
            dwell_seconds = None
            if pd.notna(hop.next_timestamp) and hop.next_timestamp <= current_time:
                dwell_seconds = (hop.next_timestamp - hop.timestamp).total_seconds()
            flags = []
            if dwell_seconds is not None and dwell_seconds < short_dwell_threshold:
                flags.append("Short dwell")
            if hop.distance_meters / 1000 > large_jump_threshold_km:
                flags.append("Long jump")
            hop_rows.append(
                {
                    "hop_id": hop.hop_id,
                    "RAT ID": hop.rat_id,
                    "Timestamp (UTC)": hop.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f"),
                    "From site": hop.from_site,
                    "To site": hop.to_site,
                    "Distance (km)": hop.distance_meters / 1000,
                    "Dwell at destination (s)": dwell_seconds,
                    "Labeled anomaly": hop.is_anomaly,
                    "Anomaly reason": (
                        anomaly_reason_label(hop.anomaly_reason)
                        if hop.is_anomaly
                        else ""
                    ),
                    "Review": ", ".join(flags),
                    "Manual anomaly": hop.hop_id in manual_anomaly_ids,
                }
            )
        st.subheader("Recent hops at playhead")
        if hop_rows:
            hop_table = pd.DataFrame(hop_rows).round(
                {"Distance (km)": 2, "Dwell at destination (s)": 1}
            )
            st.caption(
                "Check or clear the Manual anomaly boxes for the hops you want to label, "
                "then save your changes."
            )
            hop_editor_key = hashlib.sha256(
                "\0".join(hop_table["hop_id"].astype(str)).encode("utf-8")
            ).hexdigest()
            edited_hops = st.data_editor(
                hop_table,
                column_config={"hop_id": None},
                disabled=[
                    column
                    for column in hop_table.columns
                    if column != "Manual anomaly"
                ],
                hide_index=True,
                width="stretch",
                key=f"recent_hops_{hop_editor_key}",
                alt="Recent handoffs with editable manual anomaly labels",
            )
            if st.button("Save manual anomaly labels", key=f"save_{hop_editor_key}"):
                marked_hop_ids = set(
                    edited_hops.loc[edited_hops["Manual anomaly"], "hop_id"].astype(str)
                )
                try:
                    save_manual_anomalies(
                        anomalies_file, manual_anomalies, recent_hops, marked_hop_ids
                    )
                except OSError as error:
                    st.error(f"Could not save {anomalies_file.name}: {error}")
                else:
                    st.rerun(scope="app")
        else:
            st.info("No site changes have occurred by this playhead.")
        st.caption(
            f"{len(manual_anomalies)} manually marked handoff(s); "
            f"saved in {anomalies_file.name}."
        )
        if reached_end:
            st.rerun(scope="app")

    render_animation()

    st.subheader("Site changes and distance in selected interval")
    st.dataframe(
        site_summary.round({"Site-to-site distance (km)": 2}),
        hide_index=True,
        width="stretch",
    )


if __name__ == "__main__":
    main()
