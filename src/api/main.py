"""FastAPI application with recommendation endpoints."""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
from typing import Dict, Any

from ..models.schemas import (
    VenueRecommendationRequest,
    VenueRecommendationResponse,
    SocialCompatibilityRequest,
    SocialCompatibilityResponse,
    BookingRequest,
    BookingResponse,
)
from ..config import get_settings
from .dependencies import get_recommendation_system

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup
    logger.info("Starting recommendation system...")
    app.state.rec_system = await get_recommendation_system()
    logger.info("Recommendation system initialized")
    
    yield
    
    # Shutdown
    logger.info("Shutting down recommendation system...")


async def get_rec_system():
    """Dependency function to get the recommendation system from app state."""
    return app.state.rec_system


app = FastAPI(
    title="AI-Powered Venue & Social Recommendation Engine",
    description="Backend recommendation system using Gowalla dataset",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "AI-Powered Venue & Social Recommendation Engine",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post(
    f"{settings.api_prefix}/recommendations/venues",
    response_model=VenueRecommendationResponse
)
async def get_venue_recommendations(
    request: VenueRecommendationRequest,
    rec_system: Dict[str, Any] = Depends(get_rec_system)
):
    """Get personalized venue recommendations.
    
    Args:
        request: Venue recommendation request
        rec_system: Injected recommendation system
        
    Returns:
        Venue recommendations
    """
    try:
        spatial_engine = rec_system['spatial_engine']
        recommendations = spatial_engine.recommend(request)
        
        return VenueRecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations
        )
        
    except Exception as e:
        logger.error(f"Error generating venue recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    f"{settings.api_prefix}/recommendations/companions",
    response_model=SocialCompatibilityResponse
)
async def get_companion_recommendations(
    request: SocialCompatibilityRequest,
    rec_system: Dict[str, Any] = Depends(get_rec_system)
):
    """Get compatible companion recommendations.
    
    Args:
        request: Social compatibility request
        rec_system: Injected recommendation system
        
    Returns:
        Companion recommendations
    """
    try:
        social_engine = rec_system['social_engine']
        companions = social_engine.recommend_companions(request)
        
        return SocialCompatibilityResponse(
            requesting_user_id=request.user_id,
            companions=companions,
            venue_id=request.venue_id
        )
        
    except Exception as e:
        logger.error(f"Error generating companion recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    f"{settings.api_prefix}/agents/book",
    response_model=Dict[str, Any]
)
async def create_booking(
    request: BookingRequest,
    rec_system: Dict[str, Any] = Depends(get_rec_system)
):
    """Trigger AI agents to create booking.
    
    Args:
        request: Booking request
        rec_system: Injected recommendation system
        
    Returns:
        Booking workflow results
    """
    try:
        orchestrator = rec_system['booking_orchestrator']
        user_profiles = rec_system['user_profiles']
        
        # Execute booking workflow
        workflow_result = orchestrator.execute_booking_workflow(
            request,
            user_profiles
        )
        
        return workflow_result
        
    except Exception as e:
        logger.error(f"Error executing booking workflow: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(f"{settings.api_prefix}/agents/booking/{{booking_id}}")
async def get_booking_status(
    booking_id: str,
    rec_system: Dict[str, Any] = Depends(get_rec_system)
):
    """Get status of a booking.
    
    Args:
        booking_id: Booking ID
        rec_system: Injected recommendation system
        
    Returns:
        Booking status
    """
    try:
        orchestrator = rec_system['booking_orchestrator']
        booking = orchestrator.reservation_agent.get_booking_status(booking_id)
        
        if booking is None:
            raise HTTPException(status_code=404, detail="Booking not found")
        
        return booking.dict()
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving booking status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete(f"{settings.api_prefix}/agents/booking/{{booking_id}}")
async def cancel_booking(
    booking_id: str,
    rec_system: Dict[str, Any] = Depends(get_rec_system)
):
    """Cancel a booking.
    
    Args:
        booking_id: Booking ID to cancel
        rec_system: Injected recommendation system
        
    Returns:
        Cancellation status
    """
    try:
        orchestrator = rec_system['booking_orchestrator']
        cancelled = orchestrator.reservation_agent.cancel_booking(booking_id)
        
        if not cancelled:
            raise HTTPException(status_code=404, detail="Booking not found")
        
        return {"status": "cancelled", "booking_id": booking_id}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error cancelling booking: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(f"{settings.api_prefix}/users/{{user_id}}/profile")
async def get_user_profile(
    user_id: int,
    rec_system: Dict[str, Any] = Depends(get_rec_system)
):
    """Get user profile and behavioral signals.
    
    Args:
        user_id: User ID
        rec_system: Injected recommendation system
        
    Returns:
        User profile and signals
    """
    try:
        user_profiles = rec_system['user_profiles']
        user_signals = rec_system['user_signals']
        
        if user_id not in user_profiles:
            raise HTTPException(status_code=404, detail="User not found")
        
        return {
            'profile': user_profiles[user_id].dict(),
            'signals': user_signals.get(user_id, {})
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving user profile: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(f"{settings.api_prefix}/stats")
async def get_system_stats(
    rec_system: Dict[str, Any] = Depends(get_rec_system)
):
    """Get system statistics.
    
    Returns:
        System statistics
    """
    try:
        stats = rec_system['dataset_stats']
        return stats
        
    except Exception as e:
        logger.error(f"Error retrieving system stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug
    )
