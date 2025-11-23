"""Feature engineering for user behavior signals."""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import logging
from collections import defaultdict

from ..models.schemas import UserBehaviorSignals, UserProfile, Location, Coordinates
from ..config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class FeatureEngineer:
    """Extract behavioral features from check-in data."""
    
    def __init__(self, checkins_df: pd.DataFrame, social_graph_df: pd.DataFrame):
        """Initialize feature engineer.
        
        Args:
            checkins_df: Check-in data
            social_graph_df: Social network edges
        """
        self.checkins = checkins_df.copy()
        self.social_graph = social_graph_df.copy()
        
        # Ensure timestamp is datetime
        if not pd.api.types.is_datetime64_any_dtype(self.checkins['timestamp']):
            self.checkins['timestamp'] = pd.to_datetime(self.checkins['timestamp'])
        
        # Precompute friend mappings
        self.friend_map = self._build_friend_map()
        
    def _build_friend_map(self) -> Dict[int, set]:
        """Build mapping of user to their friends.
        
        Returns:
            Dictionary mapping user_id to set of friend user_ids
        """
        friend_map = defaultdict(set)
        
        for _, row in self.social_graph.iterrows():
            u1, u2 = int(row['user_id_1']), int(row['user_id_2'])
            friend_map[u1].add(u2)
            friend_map[u2].add(u1)  # Undirected friendship
        
        return dict(friend_map)
    
    def extract_temporal_patterns(self, user_id: int) -> Dict[str, any]:
        """Extract temporal behavior patterns.
        
        Args:
            user_id: User ID to analyze
            
        Returns:
            Dictionary with temporal features
        """
        user_checkins = self.checkins[self.checkins['user_id'] == user_id]
        
        if len(user_checkins) == 0:
            return {
                'preferred_hours': [],
                'preferred_days': [],
                'checkin_frequency': 0.0,
                'recency_score': 0.0
            }
        
        # Hour of day preferences
        hours = user_checkins['timestamp'].dt.hour
        hour_counts = hours.value_counts()
        preferred_hours = hour_counts.nlargest(3).index.tolist()
        
        # Day of week preferences  
        days = user_checkins['timestamp'].dt.dayofweek
        day_counts = days.value_counts()
        preferred_days = day_counts.nlargest(3).index.tolist()
        
        # Check-in frequency (per week)
        date_range = (user_checkins['timestamp'].max() - user_checkins['timestamp'].min()).days + 1
        weeks = max(date_range / 7, 1)
        checkin_frequency = len(user_checkins) / weeks
        
        # Recency score (exponential decay)
        days_since_last = (datetime.now() - user_checkins['timestamp'].max()).days
        recency_score = np.exp(-days_since_last / 30)  # 30-day half-life
        
        return {
            'preferred_hours': preferred_hours,
            'preferred_days': preferred_days,
            'checkin_frequency': float(checkin_frequency),
            'recency_score': float(recency_score)
        }
    
    def extract_spatial_patterns(self, user_id: int) -> Dict[str, float]:
        """Extract spatial behavior patterns.
        
        Args:
            user_id: User ID to analyze
            
        Returns:
            Dictionary with spatial features
        """
        user_checkins = self.checkins[self.checkins['user_id'] == user_id]
        
        if len(user_checkins) < 2:
            return {
                'avg_travel_distance': 0.0,
                'visited_area_density': 0.0,
                'exploration_vs_exploitation': 0.5
            }
        
        # Calculate distances between consecutive check-ins
        coords = user_checkins[['latitude', 'longitude']].values
        distances = []
        
        for i in range(len(coords) - 1):
            dist = self._haversine_distance(
                coords[i][0], coords[i][1],
                coords[i+1][0], coords[i+1][1]
            )
            distances.append(dist)
        
        avg_travel_distance = float(np.mean(distances)) if distances else 0.0
        
        # Area density (unique locations per square km)
        unique_coords = user_checkins[['latitude', 'longitude']].drop_duplicates()
        if len(unique_coords) > 1:
            lat_range = unique_coords['latitude'].max() - unique_coords['latitude'].min()
            lon_range = unique_coords['longitude'].max() - unique_coords['longitude'].min()
            area = max((lat_range * 111) * (lon_range * 111), 1)  # Approx km²
            visited_area_density = len(unique_coords) / area
        else:
            visited_area_density = 0.0
        
        # Exploration vs exploitation (ratio of unique to total locations)
        unique_locations = user_checkins['location_id'].nunique()
        total_checkins = len(user_checkins)
        exploration_vs_exploitation = unique_locations / total_checkins
        
        return {
            'avg_travel_distance': avg_travel_distance,
            'visited_area_density': float(visited_area_density),
            'exploration_vs_exploitation': float(exploration_vs_exploitation)
        }
    
    def extract_social_patterns(self, user_id: int) -> Dict[str, float]:
        """Extract social behavior patterns.
        
        Args:
            user_id: User ID to analyze
            
        Returns:
            Dictionary with social features
        """
        friends = self.friend_map.get(user_id, set())
        
        if not friends:
            return {
                'social_activity_score': 0.0,
                'friend_influence_score': 0.0
            }
        
        # Social activity score (normalized friend count)
        max_friends = max(len(f) for f in self.friend_map.values()) if self.friend_map else 1
        social_activity_score = len(friends) / max_friends
        
        # Friend influence score (overlap in visited locations)
        user_locations = set(self.checkins[self.checkins['user_id'] == user_id]['location_id'])
        
        if not user_locations:
            return {
                'social_activity_score': float(social_activity_score),
                'friend_influence_score': 0.0
            }
        
        friend_locations = set()
        for friend_id in friends:
            friend_locs = set(self.checkins[self.checkins['user_id'] == friend_id]['location_id'])
            friend_locations.update(friend_locs)
        
        if friend_locations:
            overlap = len(user_locations & friend_locations)
            friend_influence_score = overlap / len(user_locations)
        else:
            friend_influence_score = 0.0
        
        return {
            'social_activity_score': float(social_activity_score),
            'friend_influence_score': float(friend_influence_score)
        }
    
    def extract_engagement_metrics(self, user_id: int) -> Dict[str, float]:
        """Extract user engagement metrics.
        
        Args:
            user_id: User ID to analyze
            
        Returns:
            Dictionary with engagement metrics
        """
        user_checkins = self.checkins[self.checkins['user_id'] == user_id]
        
        if len(user_checkins) == 0:
            return {'location_diversity': 0.0}
        
        # Location diversity
        unique_locations = user_checkins['location_id'].nunique()
        total_checkins = len(user_checkins)
        location_diversity = unique_locations / total_checkins
        
        return {
            'location_diversity': float(location_diversity)
        }
    
    def extract_user_signals(self, user_id: int) -> UserBehaviorSignals:
        """Extract all behavioral signals for a user.
        
        Args:
            user_id: User ID to analyze
            
        Returns:
            UserBehaviorSignals object
        """
        temporal = self.extract_temporal_patterns(user_id)
        spatial = self.extract_spatial_patterns(user_id)
        social = self.extract_social_patterns(user_id)
        engagement = self.extract_engagement_metrics(user_id)
        
        return UserBehaviorSignals(
            user_id=user_id,
            preferred_hours=temporal['preferred_hours'],
            preferred_days=temporal['preferred_days'],
            avg_travel_distance=spatial['avg_travel_distance'],
            visited_area_density=spatial['visited_area_density'],
            exploration_vs_exploitation=spatial['exploration_vs_exploitation'],
            social_activity_score=social['social_activity_score'],
            friend_influence_score=social['friend_influence_score'],
            checkin_frequency=temporal['checkin_frequency'],
            location_diversity=engagement['location_diversity'],
            recency_score=temporal['recency_score']
        )
    
    def build_user_profiles(self) -> Dict[int, UserProfile]:
        """Build profiles for all users.
        
        Returns:
            Dictionary mapping user_id to UserProfile
        """
        logger.info("Building user profiles...")
        profiles = {}
        
        for user_id in self.checkins['user_id'].unique():
            user_checkins = self.checkins[self.checkins['user_id'] == user_id]
            
            # Calculate home location (centroid of check-ins)
            avg_lat = user_checkins['latitude'].mean()
            avg_lon = user_checkins['longitude'].mean()
            
            # Get favorite locations (most visited)
            location_counts = user_checkins['location_id'].value_counts()
            favorite_locations = location_counts.head(10).index.tolist()
            
            # Activity hours distribution
            hour_counts = user_checkins['timestamp'].dt.hour.value_counts().to_dict()
            
            profiles[user_id] = UserProfile(
                user_id=user_id,
                total_checkins=len(user_checkins),
                favorite_locations=favorite_locations,
                friend_ids=list(self.friend_map.get(user_id, [])),
                activity_hours=hour_counts,
                home_location=Coordinates(lat=avg_lat, lon=avg_lon)
            )
        
        logger.info(f"Built {len(profiles)} user profiles")
        return profiles
    
    def build_location_features(self) -> Dict[int, Location]:
        """Build features for all locations.
        
        Returns:
            Dictionary mapping location_id to Location
        """
        logger.info("Building location features...")
        locations = {}
        
        for location_id in self.checkins['location_id'].unique():
            loc_checkins = self.checkins[self.checkins['location_id'] == location_id]
            
            # Calculate average coordinates
            avg_lat = loc_checkins['latitude'].mean()
            avg_lon = loc_checkins['longitude'].mean()
            
            # Calculate popularity metrics
            total_checkins = len(loc_checkins)
            unique_visitors = loc_checkins['user_id'].nunique()
            
            # Simple popularity score
            popularity_score = np.log1p(total_checkins) * np.log1p(unique_visitors)
            
            # Estimate visit duration (time between consecutive checkins by same user)
            durations = []
            for user_id in loc_checkins['user_id'].unique():
                user_loc_checkins = loc_checkins[loc_checkins['user_id'] == user_id].sort_values('timestamp')
                if len(user_loc_checkins) > 1:
                    time_diffs = user_loc_checkins['timestamp'].diff().dt.total_seconds() / 60
                    durations.extend(time_diffs.dropna().tolist())
            
            avg_duration = float(np.median(durations)) if durations else None
            
            locations[location_id] = Location(
                location_id=location_id,
                coordinates=Coordinates(lat=avg_lat, lon=avg_lon),
                total_checkins=total_checkins,
                unique_visitors=unique_visitors,
                popularity_score=float(popularity_score),
                avg_visit_duration=avg_duration
            )
        
        logger.info(f"Built features for {len(locations)} locations")
        return locations
    
    @staticmethod
    def _haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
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
