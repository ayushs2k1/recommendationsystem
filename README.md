# AI-Powered Spatial & Social Recommendation Engine

Backend recommendation system combining hybrid ML scoring, social graph intelligence, and AI agents (GPT-5 + Stripe) for venue discovery, companion matching, and automated booking.

**Tech Stack:** Python 3.12 | FastAPI | Scikit-learn | NetworkX | LangChain | OpenRouter (GPT-5) | Stripe

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Scoring Algorithms](#scoring-algorithms)
- [Quick Start](#quick-start)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)

---

## System Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                         FastAPI REST API Layer                            │
│                  (Async, CORS-enabled, Comprehensive logging)             │
│                                                                           │
│  Endpoints:                                                               │
│  • GET  /health              • GET  /api/v1/users/{id}/profile            │
│  • POST /api/v1/venues       • GET  /api/v1/stats                         │
│  • POST /api/v1/companions   • POST /api/v1/agents/book                   │
└────────────┬──────────────────┬─────────────────┬─────────────────────────┘
             │                  │                 │
    ┌────────▼─────────┐  ┌─────▼────────┐  ┌────▼──────────────┐
    │    Spatial       │  │   Social     │  │  AI Orchestrator  │
    │  Recommender     │  │ Compatibility│  │   (3 AI Agents)   │
    │                  │  │   Engine     │  │                   │
    │ Hybrid Scoring:  │  │              │  │ ┌───────────────┐ │
    │ • SVD CF (30%)   │  │ • NetworkX   │  │ │ Reservation   │ │
    │ • Spatial (25%)  │  │ • Jaccard    │  │ │ Agent (GPT-5) │ │
    │ • Temporal (20%) │  │ • Cosine     │  │ └───────────────┘ │
    │ • Social (15%)   │  │ • Graph Dist │  │ ┌───────────────┐ │
    │ • Popularity(10%)│  │              │  │ │ Negotiation   │ │
    └────────┬─────────┘  └──────┬───────┘  │ │ Agent (GPT-5) │ │
             │                   │          │ └───────────────┘ │
             │                   │          │ ┌───────────────┐ │
             └────────┬──────────┘          │ │ Payment Agent │ │
                      │                     │ │   (Stripe)    │ │
             ┌────────▼─────────┐           │ └───────────────┘ │
             │ Feature Engine   │           │ ┌───────────────┐ │
             │                  │           │ │ Notification  │ │
             │ • User Profiles  │           │ │    Helper     │ │
             │ • Location Feat  │           │ └───────────────┘ │
             │ • Social Signals │           └───────────────────┘
             │ • Temporal Patt  │
             └────────┬─────────┘
                      │
             ┌────────▼─────────┐
             │   Data Layer     │
             │                  │
             │ • Gowalla (HF)   │
             │ • Parquet Cache  │
             │ • 100k Check-ins │
             │ • SVD Models     │
             │ • NetworkX Graph │
             └──────────────────┘

     External Integrations:
     • OpenRouter API (GPT-5): openrouter.ai/api/v1
     • Stripe API (Test Mode): api.stripe.com
```

---

## Scoring Algorithms

**Venue Score:**
```
Score = 0.30·CF + 0.25·Spatial + 0.20·Temporal + 0.15·Social + 0.10·Popularity
```
- CF: SVD collaborative filtering
- Spatial: Haversine distance decay
- Temporal: Hour-of-day cosine similarity
- Social: Friend check-in count
- Popularity: Global + local density

**Companion Compatibility:**
```
Score = 0.35·LocationOverlap + 0.25·TemporalMatch + 0.25·BehavioralSim + 0.15·SocialProximity
```
- LocationOverlap: Jaccard similarity
- TemporalMatch: Hour vector cosine
- BehavioralSim: Check-in correlation
- SocialProximity: Inverse graph distance





---

## Quick Start

```bash
# Setup
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure (optional - agents run in simulation mode without these)
echo "OPENROUTER_API_KEY=sk-or-..." > .env
echo "AGENT_MODEL=openai/gpt-5" >> .env
echo "STRIPE_SECRET_KEY=sk_test_..." >> .env

# Prepare data
python scripts/download_data.py
python scripts/train_models.py

# Run
uvicorn src.api.main:app --reload

# Test
# Import Recommendation_API.postman_collection.json into Postman
# Or visit http://localhost:8000/docs
```

---

## API Endpoints

**GET /health** - Liveness check

**POST /api/v1/recommendations/venues** - Get venue recommendations
```json
{
  "user_id": 1,
  "latitude": 40.7128,
  "longitude": -74.0060,
  "radius_km": 5.0,
  "max_results": 10
}
```

**POST /api/v1/recommendations/companions** - Find compatible companions
```json
{
  "user_id": 1,
  "venue_id": 3612,
  "event_time": "2025-12-20T19:00:00",
  "max_companions": 5
}
```

**POST /api/v1/agents/book** - Create booking (GPT-5 + Stripe)
```json
{
  "user_ids": [1, 2, 3, 4],
  "venue_id": 3612,
  "date": "2025-12-25",
  "time": "19:00",
  "party_size": 4,
  "special_requests": "Birthday dinner"
}
```
Response includes: GPT-5 negotiation rationale, GPT-5 confirmation message, Stripe PaymentIntent ID

**GET /api/v1/agents/booking/{booking_id}** - Get booking status

**DELETE /api/v1/agents/booking/{booking_id}** - Cancel booking

**GET /api/v1/users/{user_id}/profile** - User profile with behavioral signals

**GET /api/v1/stats** - Dataset statistics



---

## Configuration

**.env variables:**
```bash
OPENROUTER_API_KEY=sk-or-...    # Get from openrouter.ai/keys
AGENT_MODEL=openai/gpt-5         # Or openai/gpt-4, anthropic/claude-3.5-sonnet
STRIPE_SECRET_KEY=sk_test_...    # Get from dashboard.stripe.com/test/apikeys
STRIPE_PUBLISHABLE_KEY=pk_test_...
```

**Project structure:**
```
src/
  ├── api/main.py                    # 8 REST endpoints
  ├── models/spatial_recommender.py  # Hybrid venue scoring
  ├── models/social_recommender.py   # Companion compatibility
  ├── agents/booking_agents.py       # 3 AI agents + orchestrator
  ├── features/feature_engineering.py
  ├── data/loader.py
  └── config.py
```



---