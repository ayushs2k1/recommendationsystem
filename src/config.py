"""Configuration management for the recommendation system."""
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Environment
    environment: str = "development"
    debug: bool = True
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_prefix: str = "/api/v1"
    
    # Paths
    model_path: str = "./models"
    data_path: str = "./data"
    cache_dir: str = "./.cache"
    
    # Feature Engineering
    min_checkins_per_user: int = 5
    min_checkins_per_location: int = 3
    temporal_window_days: int = 90
    
    # Recommendation Parameters
    default_top_k: int = 10
    spatial_radius_km: float = 5.0
    compatibility_threshold: float = 0.7
    max_group_size: int = 10
    
    # AI Agents (Optional)
    openrouter_api_key: Optional[str] = None
    agent_model: str = "openai/gpt-5"
    agent_temperature: float = 0.7
    
    # Stripe Payment Processing (Optional)
    stripe_secret_key: Optional[str] = None
    stripe_publishable_key: Optional[str] = None
    
    # Monitoring
    log_level: str = "INFO"
    enable_metrics: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = False
        protected_namespaces = ('settings_',)


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
