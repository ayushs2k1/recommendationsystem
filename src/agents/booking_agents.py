"""AI Agents for automated booking and coordination."""
from typing import List, Dict, Optional, Any, TYPE_CHECKING
from datetime import datetime
import logging
import uuid
from enum import Enum

from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory

if TYPE_CHECKING:
    import stripe  # type: ignore

from ..models.schemas import (
    BookingRequest,
    BookingResponse,
    BookingStatus,
    UserProfile,
    Location
)
from ..config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class AgentType(str, Enum):
    """Types of AI agents."""
    RESERVATION = "reservation"
    NEGOTIATION = "negotiation"
    PAYMENT = "payment"


class BaseAgent:
    """Base class for AI agents."""
    
    def __init__(self, agent_type: AgentType, model_name: str = None):
        """Initialize base agent.
        
        Args:
            agent_type: Type of agent
            model_name: LLM model name
        """
        self.agent_type = agent_type
        self.model_name = model_name or settings.agent_model
        
        # Initialize LLM with OpenRouter
        if settings.openrouter_api_key:
            self.llm = ChatOpenAI(
                model=self.model_name,
                temperature=settings.agent_temperature,
                api_key=settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1"
            )
        else:
            logger.warning("OpenRouter API key not set. Agent will run in simulation mode.")
            self.llm = None
    
    def execute(self, *args, **kwargs) -> Dict[str, Any]:
        """Execute agent task. Override in subclasses."""
        raise NotImplementedError


class ReservationAgent(BaseAgent):
    """Agent for making venue reservations."""
    
    def __init__(self):
        super().__init__(AgentType.RESERVATION)
        self.booking_history: Dict[str, BookingResponse] = {}
    
    def _check_availability(self, venue_id: int, date: str, time: str, party_size: int) -> bool:
        """Check if venue has availability.
        
        In production, this would integrate with actual reservation systems
        like OpenTable, Resy, etc.
        
        Args:
            venue_id: Venue location ID
            date: Reservation date (YYYY-MM-DD)
            time: Reservation time (HH:MM)
            party_size: Number of people
            
        Returns:
            True if available, False otherwise
        """
        # Simulation logic
        logger.info(f"Checking availability for venue {venue_id} on {date} at {time} for {party_size}")
        
        # Simulate 80% availability
        import random
        return random.random() < 0.8
    
    def _make_reservation(
        self,
        venue_id: int,
        date: str,
        time: str,
        party_size: int,
        user_contact: str
    ) -> str:
        """Make actual reservation.
        
        Args:
            venue_id: Venue location ID
            date: Reservation date
            time: Reservation time
            party_size: Number of people
            user_contact: Contact information
            
        Returns:
            Confirmation number
        """
        # In production, integrate with reservation APIs
        confirmation = f"CONF-{uuid.uuid4().hex[:8].upper()}"
        logger.info(f"Made reservation {confirmation} for venue {venue_id}")
        return confirmation
    
    def execute(self, booking_request: BookingRequest) -> BookingResponse:
        """Execute reservation booking.
        
        Args:
            booking_request: Booking request details
            
        Returns:
            Booking response with status
        """
        booking_id = str(uuid.uuid4())
        
        try:
            # Use GPT-5 to analyze the booking request and provide intelligent suggestions
            llm_analysis = None
            if self.llm:
                try:
                    prompt = f"""You are a helpful restaurant reservation assistant. Analyze this booking request:
                    
Venue ID: {booking_request.venue_id}
Date: {booking_request.date}
Time: {booking_request.time}
Party Size: {booking_request.party_size}
Special Requests: {booking_request.special_requests or 'None'}

Provide a brief, friendly confirmation message (1-2 sentences) that acknowledges the booking details."""
                    
                    llm_analysis = self.llm.invoke(prompt).content
                    logger.info(f"GPT-5 Analysis: {llm_analysis}")
                except Exception as e:
                    logger.warning(f"LLM call failed: {e}")
            
            # Check availability
            available = self._check_availability(
                booking_request.venue_id,
                booking_request.date,
                booking_request.time,
                booking_request.party_size
            )
            
            if not available:
                # Use GPT-5 for alternative suggestions if available
                fail_message = "Venue not available at requested time. Please try alternative times."
                if self.llm and llm_analysis:
                    try:
                        alt_prompt = f"""The venue is not available at the requested time ({booking_request.time} on {booking_request.date}). 
Suggest 2-3 alternative time slots in a friendly, helpful way (keep it brief, 1-2 sentences)."""
                        fail_message = self.llm.invoke(alt_prompt).content
                        logger.info(f"GPT-5 Alternative Suggestions: {fail_message}")
                    except Exception as e:
                        logger.warning(f"LLM alternative suggestions failed: {e}")
                
                response = BookingResponse(
                    booking_id=booking_id,
                    status=BookingStatus.FAILED,
                    venue_id=booking_request.venue_id,
                    message=fail_message
                )
            else:
                # Make reservation
                confirmation = self._make_reservation(
                    booking_request.venue_id,
                    booking_request.date,
                    booking_request.time,
                    booking_request.party_size,
                    f"users_{','.join(map(str, booking_request.user_ids))}"
                )
                
                # Estimate cost (simulation)
                estimated_cost = booking_request.party_size * 50.0  # $50 per person
                
                # Use GPT-5 to generate personalized confirmation message
                confirmation_message = f"Reservation confirmed! Confirmation number: {confirmation}"
                if self.llm and llm_analysis:
                    confirmation_message = llm_analysis
                
                response = BookingResponse(
                    booking_id=booking_id,
                    status=BookingStatus.CONFIRMED,
                    venue_id=booking_request.venue_id,
                    confirmation_number=confirmation,
                    estimated_cost=estimated_cost,
                    message=confirmation_message
                )
            
            # Store in history
            self.booking_history[booking_id] = response
            
            return response
            
        except Exception as e:
            logger.error(f"Booking failed: {e}")
            return BookingResponse(
                booking_id=booking_id,
                status=BookingStatus.FAILED,
                venue_id=booking_request.venue_id,
                message=f"Booking failed due to error: {str(e)}"
            )
    
    def cancel_booking(self, booking_id: str) -> bool:
        """Cancel an existing booking.
        
        Args:
            booking_id: Booking ID to cancel
            
        Returns:
            True if cancelled successfully
        """
        if booking_id in self.booking_history:
            booking = self.booking_history[booking_id]
            booking.status = BookingStatus.CANCELLED
            logger.info(f"Cancelled booking {booking_id}")
            return True
        return False
    
    def get_booking_status(self, booking_id: str) -> Optional[BookingResponse]:
        """Get status of a booking.
        
        Args:
            booking_id: Booking ID
            
        Returns:
            Booking response or None if not found
        """
        return self.booking_history.get(booking_id)


class NegotiationAgent(BaseAgent):
    """Agent for coordinating group availability and preferences."""
    
    def __init__(self):
        super().__init__(AgentType.NEGOTIATION)
    
    def execute(
        self,
        user_ids: List[int],
        venue_id: int,
        user_profiles: Dict[int, UserProfile],
        proposed_times: List[str]
    ) -> Dict[str, Any]:
        """Negotiate optimal time for group.
        
        Args:
            user_ids: List of user IDs in the group
            venue_id: Target venue
            user_profiles: User profile dictionary
            proposed_times: List of proposed time slots
            
        Returns:
            Dictionary with negotiation results
        """
        logger.info(f"Negotiating time for {len(user_ids)} users at venue {venue_id}")
        
        # Analyze user preferences
        user_preferences = {}
        for user_id in user_ids:
            if user_id in user_profiles:
                profile = user_profiles[user_id]
                # Extract preferred hours from activity pattern
                preferred_hours = sorted(
                    profile.activity_hours.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:3]
                user_preferences[user_id] = [h[0] for h in preferred_hours]
            else:
                user_preferences[user_id] = [18, 19, 20]  # Default evening
        
        # Score each proposed time
        time_scores = {}
        for time_slot in proposed_times:
            # Parse hour from time slot (HH:MM format)
            hour = int(time_slot.split(':')[0])
            
            # Calculate how many users prefer this time
            score = sum(
                1 for user_id in user_ids
                if hour in user_preferences.get(user_id, [])
            )
            time_scores[time_slot] = score
        
        # Get best time
        best_time = max(time_scores.items(), key=lambda x: x[1])
        
        result = {
            'recommended_time': best_time[0],
            'consensus_score': best_time[1] / len(user_ids),
            'user_preferences': user_preferences,
            'time_scores': time_scores
        }
        
        # Use GPT-5 to provide intelligent negotiation insights
        if self.llm:
            try:
                prompt = f"""You are a group coordination assistant. Analyze this group scheduling situation:

Group Size: {len(user_ids)} people
Proposed Times: {', '.join(proposed_times)}
User Activity Patterns: {user_preferences}
Best Time Found: {best_time[0]} (matches {best_time[1]} out of {len(user_ids)} preferences)

Provide a brief, friendly message (2-3 sentences) explaining why this time works well for the group or suggesting how to handle any conflicts."""
                
                llm_insight = self.llm.invoke(prompt).content
                result['llm_recommendation'] = llm_insight
                logger.info(f"GPT-5 Negotiation Insight: {llm_insight}")
            except Exception as e:
                logger.warning(f"LLM negotiation insight failed: {e}")
        
        return result


class PaymentAgent(BaseAgent):
    """Agent for handling payment processing with Stripe integration."""
    
    def __init__(self):
        super().__init__(AgentType.PAYMENT)
        self.transactions: Dict[str, Dict] = {}
        
        # Initialize Stripe if API key is available
        if settings.stripe_secret_key:
            try:
                import stripe  # type: ignore
                stripe.api_key = settings.stripe_secret_key
                self.stripe = stripe
                logger.info("Stripe payment integration enabled (Test Mode)")
            except ImportError:
                logger.warning("Stripe library not installed. Payment will run in simulation mode.")
                self.stripe = None
        else:
            logger.info("Stripe API key not set. Payment will run in simulation mode.")
            self.stripe = None
    
    def _create_stripe_payment_intent(self, amount: float, booking_id: str) -> Optional[str]:
        """Create a Stripe Payment Intent.
        
        Args:
            amount: Amount in dollars
            booking_id: Associated booking ID
            
        Returns:
            Payment Intent ID or None if failed
        """
        if not self.stripe:
            return None
        
        try:
            # Convert dollars to cents (Stripe uses smallest currency unit)
            amount_cents = int(amount * 100)
            
            payment_intent = self.stripe.PaymentIntent.create(
                amount=amount_cents,
                currency="usd",
                metadata={
                    "booking_id": booking_id,
                    "integration": "recommendation_system"
                },
                description=f"Reservation booking {booking_id}"
            )
            
            logger.info(f"Created Stripe Payment Intent: {payment_intent.id}")
            return payment_intent.id
            
        except Exception as e:
            logger.error(f"Stripe Payment Intent creation failed: {e}")
            return None
    
    def execute(
        self,
        booking_id: str,
        user_ids: List[int],
        total_amount: float,
        split_method: str = "equal"
    ) -> Dict[str, Any]:
        """Process payment for a booking using Stripe.
        
        Args:
            booking_id: Associated booking ID
            user_ids: List of user IDs sharing the cost
            total_amount: Total amount to charge
            split_method: How to split cost ("equal", "custom")
            
        Returns:
            Payment transaction details
        """
        logger.info(f"Processing payment for booking {booking_id}: ${total_amount}")
        
        transaction_id = f"TXN-{uuid.uuid4().hex[:8].upper()}"
        
        # Split amount
        if split_method == "equal":
            per_person = total_amount / len(user_ids)
            split_amounts = {user_id: per_person for user_id in user_ids}
        else:
            # Custom split would be passed as parameter
            split_amounts = {user_id: total_amount / len(user_ids) for user_id in user_ids}
        
        # Process payment with Stripe
        payment_intent_id = None
        payment_status = 'completed'
        payment_method = 'simulation'
        
        if self.stripe:
            payment_intent_id = self._create_stripe_payment_intent(total_amount, booking_id)
            if payment_intent_id:
                payment_status = 'pending_confirmation'  # Requires customer confirmation
                payment_method = 'stripe'
                logger.info(f"Stripe payment created: {payment_intent_id}")
            else:
                logger.warning("Stripe payment failed, falling back to simulation")
        
        transaction = {
            'transaction_id': transaction_id,
            'booking_id': booking_id,
            'total_amount': total_amount,
            'split_amounts': split_amounts,
            'status': payment_status,
            'payment_method': payment_method,
            'stripe_payment_intent_id': payment_intent_id,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        self.transactions[transaction_id] = transaction
        
        return transaction


def send_notification(
    user_ids: List[int],
    message: str,
    notification_type: str = "booking_confirmation"
) -> Dict[str, Any]:
    """Send notification to users.
    
    Simple helper function for logging notifications.
    In production, integrate with email/SMS/push notification services.
    
    Args:
        user_ids: List of user IDs to notify
        message: Notification message
        notification_type: Type of notification
        
    Returns:
        Notification delivery status
    """
    logger.info(f"📧 {notification_type}: Notifying {len(user_ids)} users")
    
    notification_id = f"NOTIF-{uuid.uuid4().hex[:8].upper()}"
    
    for user_id in user_ids:
        logger.info(f"  → User {user_id}: {message}")
    
    return {
        'notification_id': notification_id,
        'user_ids': user_ids,
        'message': message,
        'type': notification_type,
        'timestamp': datetime.utcnow().isoformat(),
        'delivered': True
    }


class BookingOrchestrator:
    """Orchestrates multiple agents for complete booking workflow."""
    
    def __init__(self):
        """Initialize booking orchestrator with AI agents."""
        self.reservation_agent = ReservationAgent()
        self.negotiation_agent = NegotiationAgent()
        self.payment_agent = PaymentAgent()
    
    def execute_booking_workflow(
        self,
        booking_request: BookingRequest,
        user_profiles: Dict[int, UserProfile],
        venue_info: Optional[Location] = None
    ) -> Dict[str, Any]:
        """Execute complete booking workflow with all agents.
        
        Args:
            booking_request: Booking request
            user_profiles: User profiles for negotiation
            venue_info: Optional venue information
            
        Returns:
            Complete workflow results
        """
        logger.info("Starting booking workflow orchestration")
        
        workflow_result = {
            'booking_request': booking_request.dict(),
            'steps': []
        }
        
        # Step 1: Negotiate optimal time if multiple options
        if len(booking_request.user_ids) > 1:
            proposed_times = [booking_request.time]  # Could have alternatives
            negotiation_result = self.negotiation_agent.execute(
                booking_request.user_ids,
                booking_request.venue_id,
                user_profiles,
                proposed_times
            )
            workflow_result['steps'].append({
                'step': 'negotiation',
                'result': negotiation_result
            })
        
        # Step 2: Make reservation
        booking_response = self.reservation_agent.execute(booking_request)
        workflow_result['booking_response'] = booking_response.dict()
        workflow_result['steps'].append({
            'step': 'reservation',
            'result': booking_response.dict()
        })
        
        # Step 3: Process payment (if booking confirmed)
        if booking_response.status == BookingStatus.CONFIRMED and booking_response.estimated_cost:
            payment_result = self.payment_agent.execute(
                booking_response.booking_id,
                booking_request.user_ids,
                booking_response.estimated_cost
            )
            workflow_result['steps'].append({
                'step': 'payment',
                'result': payment_result
            })
        
        # Step 4: Send notifications
        if booking_response.status == BookingStatus.CONFIRMED:
            message = f"Your reservation at venue {booking_request.venue_id} is confirmed! " \
                     f"Date: {booking_request.date}, Time: {booking_request.time}. " \
                     f"Confirmation: {booking_response.confirmation_number}"
        else:
            message = f"Reservation attempt failed: {booking_response.message}"
        
        notification_result = send_notification(
            booking_request.user_ids,
            message,
            "booking_confirmation"
        )
        workflow_result['steps'].append({
            'step': 'notification',
            'result': notification_result
        })
        
        workflow_result['status'] = 'completed'
        workflow_result['final_status'] = booking_response.status
        
        return workflow_result
