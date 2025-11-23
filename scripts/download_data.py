#!/usr/bin/env python
"""Script to download and prepare Gowalla dataset."""
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import GowallaDataLoader

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Download and prepare dataset."""
    logger.info("Starting dataset download...")
    
    loader = GowallaDataLoader()
    
    # Download and process data
    checkins_df, social_graph_df = loader.load_all_data()
    
    # Print statistics
    stats = loader.get_dataset_stats()
    
    logger.info("Dataset Statistics:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")
    
    logger.info("Dataset download and preparation complete!")


if __name__ == "__main__":
    main()
