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
