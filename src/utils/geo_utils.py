"""Utility functions for distance calculations and geospatial operations."""
import numpy as np
from typing import Tuple


def haversine_distance(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float
) -> float:
    """Calculate haversine distance between two points.
    
    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates
        
    Returns:
        Distance in kilometers
    """
    R = 6371  # Earth radius in km
    
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return R * c


def calculate_bounding_box(
    lat: float,
    lon: float,
    radius_km: float
) -> Tuple[float, float, float, float]:
    """Calculate bounding box for a given point and radius.
    
    Args:
        lat: Center latitude
        lon: Center longitude
        radius_km: Radius in kilometers
        
    Returns:
        Tuple of (min_lat, max_lat, min_lon, max_lon)
    """
    # Approximate degrees per km
    lat_degree = radius_km / 111.0
    lon_degree = radius_km / (111.0 * np.cos(np.radians(lat)))
    
    min_lat = lat - lat_degree
    max_lat = lat + lat_degree
    min_lon = lon - lon_degree
    max_lon = lon + lon_degree
    
    return min_lat, max_lat, min_lon, max_lon
