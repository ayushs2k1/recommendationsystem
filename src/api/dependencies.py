"""Dependency injection for FastAPI."""
from typing import Dict, Any
import logging
from functools import lru_cache

from ..data.loader import GowallaDataLoader
from ..features.feature_engineering import FeatureEngineer
from ..models.spatial_recommender import SpatialRecommendationEngine
from ..models.social_recommender import SocialCompatibilityEngine
from ..agents.booking_agents import BookingOrchestrator
from ..config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@lru_cache()
async def get_recommendation_system() -> Dict[str, Any]:
    """Initialize and return the complete recommendation system.
    
    This is cached so it's only initialized once.
    
    Returns:
        Dictionary containing all system components
    """
    logger.info("Initializing recommendation system...")
    
    # Load data
    loader = GowallaDataLoader()
    checkins_df, social_graph_df = loader.load_all_data()
    dataset_stats = loader.get_dataset_stats()
    
    # Build features
    feature_engineer = FeatureEngineer(checkins_df, social_graph_df)
    user_profiles = feature_engineer.build_user_profiles()
    location_features = feature_engineer.build_location_features()
    
    # Extract user behavioral signals
    logger.info("Extracting user behavioral signals...")
    user_signals = {}
    for user_id in list(user_profiles.keys())[:1000]:  # Limit for demo
        try:
            signals = feature_engineer.extract_user_signals(user_id)
            user_signals[user_id] = signals
        except Exception as e:
            logger.warning(f"Failed to extract signals for user {user_id}: {e}")
    
    # Initialize recommendation engines
    spatial_engine = SpatialRecommendationEngine(
        checkins_df,
        user_profiles,
        location_features,
        feature_engineer.friend_map
    )
    
    social_engine = SocialCompatibilityEngine(
        checkins_df,
        social_graph_df,
        user_profiles,
        user_signals
    )
    
    # Initialize booking orchestrator
    booking_orchestrator = BookingOrchestrator()
    
    logger.info("Recommendation system initialized successfully")
    
    return {
        'spatial_engine': spatial_engine,
        'social_engine': social_engine,
        'booking_orchestrator': booking_orchestrator,
        'user_profiles': user_profiles,
        'location_features': location_features,
        'user_signals': user_signals,
        'dataset_stats': dataset_stats,
        'checkins_df': checkins_df,
        'social_graph_df': social_graph_df
    }
