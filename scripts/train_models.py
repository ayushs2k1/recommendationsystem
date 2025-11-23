#!/usr/bin/env python
"""Script to train recommendation models."""
import logging
import sys
from pathlib import Path
import pickle

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import GowallaDataLoader
from src.features.feature_engineering import FeatureEngineer
from src.models.spatial_recommender import SpatialRecommendationEngine
from src.models.social_recommender import SocialCompatibilityEngine
from src.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)
settings = get_settings()


def main():
    """Train recommendation models."""
    logger.info("Starting model training...")
    
    # Create output directory
    model_path = Path(settings.model_path)
    model_path.mkdir(parents=True, exist_ok=True)
    
    # Load data
    loader = GowallaDataLoader()
    checkins_df, social_graph_df = loader.load_all_data()
    
    # Load or build features
    feature_engineer = FeatureEngineer(checkins_df, social_graph_df)
    
    try:
        logger.info("Loading preprocessed features...")
        with open(model_path / "user_profiles.pkl", "rb") as f:
            user_profiles = pickle.load(f)
        with open(model_path / "location_features.pkl", "rb") as f:
            location_features = pickle.load(f)
        with open(model_path / "user_signals.pkl", "rb") as f:
            user_signals = pickle.load(f)
    except FileNotFoundError:
        logger.info("Preprocessed features not found. Building from scratch...")
        user_profiles = feature_engineer.build_user_profiles()
        location_features = feature_engineer.build_location_features()
        user_signals = {}
        for user_id in list(user_profiles.keys())[:1000]:
            try:
                user_signals[user_id] = feature_engineer.extract_user_signals(user_id)
            except:
                pass
    
    # Train spatial recommendation engine
    logger.info("Training spatial recommendation engine...")
    spatial_engine = SpatialRecommendationEngine(
        checkins_df,
        user_profiles,
        location_features,
        feature_engineer.friend_map
    )
    
    # Save spatial model
    with open(model_path / "spatial_engine.pkl", "wb") as f:
        pickle.dump(spatial_engine, f)
    
    logger.info("Spatial recommendation engine trained and saved")
    
    # Train social compatibility engine
    logger.info("Training social compatibility engine...")
    social_engine = SocialCompatibilityEngine(
        checkins_df,
        social_graph_df,
        user_profiles,
        user_signals
    )
    
    # Save social model
    with open(model_path / "social_engine.pkl", "wb") as f:
        pickle.dump(social_engine, f)
    
    logger.info("Social compatibility engine trained and saved")
    
    logger.info("Model training complete!")
    logger.info(f"Models saved to {model_path}")


if __name__ == "__main__":
    main()
