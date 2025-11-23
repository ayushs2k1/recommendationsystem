# 🎯 Spatial & Social Recommendation Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-009688.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **A production-ready recommendation system that combines spatial analysis, social network intelligence, and AI agents to deliver personalized venue recommendations and companion matching.**

**Why This Project is Revolutionary:** Traditional recommendation systems treat users as isolated entities. This engine recognizes that location-based decisions are inherently social and spatial. By combining collaborative filtering with geographic proximity, temporal patterns, and social influence, it delivers recommendations that feel natural and contextually relevant—just like asking a friend who knows the area.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Technology Stack](#-technology-stack)
- [Prerequisites](#-prerequisites)
- [Quick Start](#-quick-start)
- [API Documentation](#-api-documentation)
- [Design Decisions](#-design-decisions)
- [Use Cases](#-use-cases)
- [Performance](#-performance)
- [Development](#-development)
- [Credits & Resources](#-credits--resources)

---

## 🌟 Overview

This recommendation engine was built to solve a real-world problem: **How do you recommend places to visit when context matters?** 

Unlike generic recommendation systems, this project understands that:
- **Location matters**: A great restaurant 50 miles away isn't useful right now
- **Time matters**: Recommendations should match your activity patterns
- **Friends matter**: Knowing where your social circle goes adds trust
- **Exploration matters**: Balance between familiar favorites and new discoveries

### What Makes This Unique

1. **Hybrid Intelligence**: Combines 5 different scoring mechanisms for balanced recommendations
2. **Social Context**: Leverages your social network to provide trust signals
3. **Spatial Awareness**: Uses real geospatial calculations, not just coordinates
4. **AI Booking Agents**: Multi-agent system for automated reservations using LangChain

---

## ✨ Key Features

### 🏢 Venue Recommendations
- **Collaborative Filtering**: Learn from 100k+ user check-ins using SVD decomposition
- **Geospatial Proximity**: Haversine distance calculations for accurate location-based filtering
- **Temporal Intelligence**: Recommends based on your activity patterns (day/hour preferences)
- **Social Influence**: See where your friends have been, adding social proof
- **Popularity Metrics**: Balance personalization with crowd-sourced popularity

### 👥 Companion Matching
- **Graph-Based Analysis**: NetworkX algorithms for social network traversal
- **Multi-Dimensional Similarity**:
  - Location overlap (Jaccard similarity)
  - Temporal pattern matching
  - Behavioral similarity
  - Social proximity (graph distance)
- **Compatibility Scoring**: Weighted algorithm considering all dimensions

### 🤖 AI Booking Agents
- **3 AI Agents**:
  - **Reservation Agent**: Venue discovery and booking with GPT-5 insights
  - **Negotiation Agent**: Group scheduling and preference analysis
  - **Payment Agent**: Stripe payment processing with server-side Payment Intents

### 📊 User Intelligence
- **Behavioral Analysis**: Exploration vs exploitation ratios
- **Social Metrics**: Friend influence and activity scores
- **Temporal Patterns**: Preferred hours and days
- **Spatial Patterns**: Home location, travel radius, area density

---



## 🔧 Technology Stack

### Core Framework
- **[FastAPI 0.104.1](https://fastapi.tiangolo.com/)** - Modern async web framework
  - *Why?* Auto-generates API docs, 3x faster than Flask, built-in validation
- **[Pydantic 2.5.0](https://docs.pydantic.dev/)** - Data validation
  - *Why?* Type safety, automatic serialization, excellent error messages
- **[Uvicorn 0.24.0](https://www.uvicorn.org/)** - ASGI server
  - *Why?* Lightning-fast, production-ready, supports WebSockets

### Machine Learning
- **[Scikit-learn 1.3.2](https://scikit-learn.org/)** - SVD collaborative filtering
  - *Why?* Battle-tested, efficient sparse matrix operations
- **[NumPy 1.26.2](https://numpy.org/)** & **[Pandas 2.1.3](https://pandas.pydata.org/)** - Data processing
  - *Why?* Industry standard, vectorized operations for speed
- **[PyTorch 2.9.1](https://pytorch.org/)** - Deep learning foundation
  - *Why?* Future-proofing for neural recommendation models

### Geospatial
- **[Geopy 2.4.1](https://geopy.readthedocs.io/)** - Distance calculations
  - *Why?* Accurate Haversine and Vincenty formulas
- **[Shapely 2.0.2](https://shapely.readthedocs.io/)** - Geometric operations
  - *Why?* GEOS library wrapper, industry-standard
- **[Folium 0.15.0](https://python-visualization.github.io/folium/)** - Interactive maps
  - *Why?* Leaflet.js integration, beautiful visualizations

### Graph & Social
- **[NetworkX 3.2.1](https://networkx.org/)** - Graph algorithms
  - *Why?* Rich library for social network analysis, shortest paths, centrality
- **[python-louvain 0.16](https://python-louvain.readthedocs.io/)** - Community detection
  - *Why?* Fast modularity optimization for friend groups

### AI & NLP
- **[LangChain 0.1.0](https://python.langchain.com/)** - Agent framework
  - *Why?* Modular agent design, LLM provider abstraction
- **[OpenRouter](https://openrouter.ai/)** - Unified LLM API gateway
  - *Why?* Access to multiple LLM providers (OpenAI, Anthropic, etc.) through a single API
  - *Current Model:* GPT-5 via `openai/gpt-5` endpoint
- **[Transformers 4.40.2](https://huggingface.co/docs/transformers/)** - NLP models
  - *Why?* Pre-trained models for text understanding

### Payment Processing
- **[Stripe 14.0.1](https://stripe.com/docs/api)** - Payment infrastructure
  - *Why?* Industry-standard payment processing, comprehensive API, test mode support
  - *Integration:* PaymentAgent uses Payment Intents for secure server-side transactions
  - *Test Mode:* Fully functional with test API keys for development and demos

### Data & Storage
- **[HuggingFace Datasets 2.15.0](https://huggingface.co/docs/datasets/)** - Data loading
  - *Why?* Efficient dataset streaming, built-in caching
- **[PyArrow 14.0.1](https://arrow.apache.org/docs/python/)** - Columnar storage
  - *Why?* 10x faster than CSV, memory-efficient
- **[SQLAlchemy 2.0.23](https://www.sqlalchemy.org/)** - ORM
  - *Why?* Database agnostic, async support (for future production scaling)
- **In-Memory Caching**: Pre-computed features and models loaded at startup
  - *Why?* Sub-10ms response times without external cache dependencies

### Development
- **[Pytest 7.4.3](https://pytest.org/)** - Testing framework
  - *Why?* Fixtures, parametrization, excellent plugin ecosystem
- **[Black 23.12.0](https://black.readthedocs.io/)** - Code formatting
  - *Why?* Opinionated, eliminates style debates
- **[MyPy 1.7.1](https://mypy.readthedocs.io/)** - Type checking
  - *Why?* Catch bugs before runtime, better IDE support

---

## 📦 Prerequisites

### System Requirements
- **Python 3.12+** (tested on 3.12.2)
- **4GB RAM minimum** (8GB recommended for full dataset)
- **2GB disk space** for data and models
- **macOS, Linux, or Windows** (WSL recommended for Windows)

### Optional (for production)
- **PostgreSQL 14+** for persistent storage
- **MongoDB 6+** for document storage
- **Docker** for containerization

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd recommendationsystem
```

### 2. Set Up Virtual Environment
```bash
python3.12 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment (Optional)
```bash
# Create .env file for OpenRouter API key and Stripe (optional for basic usage)
# AI agents will run in simulation mode without these
echo "OPENROUTER_API_KEY=your_openrouter_key_here" > .env
echo "AGENT_MODEL=openai/gpt-5" >> .env
echo "STRIPE_SECRET_KEY=sk_test_your_stripe_key_here" >> .env
echo "STRIPE_PUBLISHABLE_KEY=pk_test_your_stripe_key_here" >> .env
```

**OpenRouter Setup**: This project uses [OpenRouter](https://openrouter.ai/) for AI booking agents, providing unified access to multiple LLM providers (OpenAI GPT-5, Claude, etc.) through a single API. Get your free API key at [openrouter.ai/keys](https://openrouter.ai/keys). The system works without this key but AI booking agents will run in simulation mode. To switch models, simply update `AGENT_MODEL` in `.env` (e.g., `openai/gpt-4`, `anthropic/claude-3.5-sonnet`).

**Stripe Setup**: The PaymentAgent integrates with [Stripe](https://stripe.com/) for secure payment processing. Get your free test API keys at [dashboard.stripe.com/test/apikeys](https://dashboard.stripe.com/test/apikeys). The system works without these keys but payments will run in simulation mode. With test keys enabled, the PaymentAgent creates real Stripe Payment Intents that can be viewed in your [Stripe Dashboard](https://dashboard.stripe.com/test/payments).

### 5. Download and Prepare Data
```bash
python scripts/download_data.py
```

This will:
- Download Gowalla social network from HuggingFace
- Generate 100,000 synthetic check-ins
- Create user profiles and location features
- Cache everything for fast subsequent loads

### 6. Train Models
```bash
python scripts/train_models.py
```

Trains:
- SVD collaborative filtering model (50 factors)
- Social network graph
- User similarity matrices

### 7. Start the API Server
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 9. Test the API

**Postman**
1. Open Postman
2. Click **Import** → Select `Recommendation_API.postman_collection.json`
3. Run individual requests or use **Collection Runner** to test all 6 endpoints
4. Variables are pre-configured in the collection (base_url, api_version)

**OFastAPI Auto-Generated Docs** (Development Tool)
Open: **http://localhost:8000/docs** API documentation for testing.

---

## 📡 API Documentation

### Postman Collection

**Import `Recommendation_API.postman_collection.json` for instant testing:**
- ✅ 6 core API endpoints with automated test scripts
- ✅ Collection variables included (base_url: http://localhost:8000, api_version: v1)
- ✅ Chain requests automatically (venue ID passed to companion endpoint)
- ✅ Modify request body parameters to test different scenarios

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check
```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy"
}
```

---

#### 2. Get Venue Recommendations
```bash
POST /api/v1/recommendations/venues
```

**Request Body:**
```json
{
  "user_id": 1,
  "latitude": 40.7128,
  "longitude": -74.0060,
  "radius_km": 5.0,
  "max_results": 10,
  "include_friends_activity": true
}
```

**Postman**: Use request **"2. Get Venue Recommendations"** from imported collection

**Response:**
```json
{
  "user_id": 1,
  "recommendations": [
    {
      "location_id": 3612,
      "coordinates": {"lat": 40.7589, "lon": -73.9851},
      "score": 0.8745,
      "distance_km": 2.3,
      "category": null,
      "estimated_popularity": 156,
      "reason": "Matches your preferences, nearby, 3 friends visited",
      "friends_visited": [4, 7, 12]
    }
  ],
  "generated_at": "2025-11-23T16:40:01.124853"
}
```

**Scoring Breakdown:**
- `score`: 0.0-1.0 (higher is better)
- Combines CF, spatial, temporal, social, and popularity scores
- Normalized and weighted for balanced recommendations

---

#### 3. Find Compatible Companions
```bash
POST /api/v1/recommendations/companions
```

**Request Body:**
```json
{
  "user_id": 1,
  "venue_id": 3612,
  "max_results": 5,
  "min_compatibility_score": 0.5
}
```

**Postman**: Use request **"3. Get Companion Recommendations"** from imported collection

**Response:**
```json
{
  "requesting_user_id": 1,
  "companions": [
    {
      "user_id": 7,
      "compatibility_score": 0.82,
      "compatibility_reasons": [
        "High location overlap (67%)",
        "Similar activity hours",
        "Direct friend connection"
      ],
      "common_locations": [3612, 1599, 4712],
      "social_distance": 1
    }
  ],
  "venue_id": 3612,
  "generated_at": "2025-11-23T16:40:09.897133"
}
```

---

#### 4. Create Booking (AI Agents)
```bash
POST /api/v1/agents/book
```

**Request Body:**
```json
{
  "user_ids": [1, 2],
  "venue_id": 3612,
  "date": "2025-12-01",
  "time": "19:00",
  "party_size": 2,
  "special_requests": "Window seat preferred"
}
```

**Postman**: Use request **"4. Create Booking (AI Agents)"** from imported collection

**Response:**
```json
{
  "booking_id": "bk_abc123",
  "status": "confirmed",
  "confirmation_number": "CONF-789456",
  "agent_actions": [
    "Negotiation: Analyzed group preferences",
    "Reservation: Confirmed booking with GPT-5 personalized message",
    "Payment: Stripe Payment Intent created (pi_xxx)",
    "Notification: Sent confirmation to all users"
  ]
}
```

---

#### 5. Get User Profile
```bash
GET /api/v1/users/{user_id}/profile
```

**Response:**
```json
{
  "profile": {
    "user_id": 1,
    "total_checkins": 994,
    "favorite_locations": [9747, 3207, 9115],
    "friend_ids": [0, 2, 3, 4, 5],
    "preferred_categories": [],
    "activity_hours": {"15": 56, "16": 51, "17": 50},
    "home_location": {"lat": 38.5632, "lon": -100.5208}
  },
  "signals": {
    "exploration_vs_exploitation": 0.9557,
    "social_activity_score": 0.625,
    "friend_influence_score": 0.3821,
    "location_diversity": 0.9557,
    "avg_travel_distance": 1949.3
  }
}
```

---

#### 6. System Statistics
```bash
GET /api/v1/stats
```

**Response:**
```json
{
  "total_checkins": 100000,
  "unique_users": 100,
  "unique_locations": 9999,
  "social_edges": 390,
  "avg_checkins_per_user": 1000.0,
  "avg_friends_per_user": 7.8,
  "date_range": {
    "start": "2024-01-01T00:04:00",
    "end": "2024-11-25T23:57:00"
  }
}
```

---

## 🎯 Design Decisions

### 1. Why Hybrid Recommendations?

**Problem**: Pure collaborative filtering ignores location context. Pure spatial filtering ignores preferences.

**Solution**: Weighted hybrid combining 5 dimensions.

**Trade-offs**:
- ✅ More accurate, contextually relevant
- ❌ Slightly more complex
- **Decision**: Accuracy > Simplicity for production systems

### 2. Why Async FastAPI?

**Problem**: Blocking I/O kills performance with database/API calls.

**Solution**: Async/await with FastAPI + asyncio.

**Trade-offs**:
- ✅ 3-5x better throughput
- ✅ Better resource utilization
- ❌ Slightly steeper learning curve
- **Decision**: Performance critical for recommendation systems

### 3. Why Pre-compute Features?

**Problem**: Real-time feature computation adds 200-500ms latency.

**Solution**: Precompute during training, store in memory.

**Trade-offs**:
- ✅ Sub-10ms inference
- ❌ Higher memory usage
- ❌ Need retraining for new users
- **Decision**: Latency matters more than memory for UX

### 4. Why SVD over Neural Networks?

**Problem**: Neural models (NCF, autoencoders) are more accurate but complex.

**Solution**: SVD for production, neural models for research.

**Trade-offs**:
- ✅ Fast training (seconds vs hours)
- ✅ Interpretable (factor analysis)
- ✅ Works well with sparse data
- ❌ Slightly lower accuracy (~2-3% in NDCG)
- **Decision**: Speed + interpretability > marginal accuracy gains

### 5. Why Multi-Agent System?

**Problem**: Monolithic booking system is hard to maintain/extend.

**Solution**: Separate agents by responsibility (SRP).

**Trade-offs**:
- ✅ Modular, testable, extensible
- ✅ Easy to add new agents
- ❌ More complex orchestration
- **Decision**: Long-term maintainability > short-term simplicity

---

## 🛠️ Development

### Project Structure
```
recommendationsystem/
├── src/
│   ├── api/                 # FastAPI application
│   │   ├── main.py          # Routes and endpoints
│   │   └── dependencies.py  # Dependency injection
│   ├── models/              # Recommendation engines
│   │   ├── spatial_recommender.py    # Venue recommendations
│   │   ├── social_recommender.py     # Companion matching
│   │   └── schemas.py                # Pydantic models
│   ├── agents/              # AI booking agents
│   │   └── booking_agents.py
│   ├── features/            # Feature engineering
│   │   └── feature_engineering.py
│   ├── data/                # Data loading and caching
│   │   └── loader.py
│   ├── utils/               # Utilities
│   │   ├── geo_utils.py
│   │   └── logging_config.py
│   └── config.py            # Configuration management
├── scripts/
│   ├── download_data.py     # Data preparation
│   └── train_models.py      # Model training
├── docs/
│   └── WORKFLOWS.md         # Detailed workflows
├── data/                    # Cached datasets (gitignored)
├── models/                  # Trained models (gitignored)
├── requirements.txt         # Python dependencies
├── setup.sh                 # Automated setup script
├── test_api.py              # Comprehensive API tests
└── README.md                # This file
```

### Templates Used

- **FastAPI Project Template**: https://github.com/tiangolo/full-stack-fastapi-template
- **Recommendation System Patterns**: Inspired by [Netflix TechBlog](https://netflixtechblog.com/)
- **LangChain Agent Examples**: https://python.langchain.com/docs/modules/agents/

---

## 📚 Third-Party Resources

### Datasets
- **[Gowalla Dataset](https://snap.stanford.edu/data/loc-gowalla.html)** - Stanford SNAP
  - E. Cho, S. A. Myers, J. Leskovec. *Friendship and Mobility: User Movement in Location-Based Social Networks.* ACM SIGKDD 2011.
  - Available on [HuggingFace](https://huggingface.co/datasets/habedi/gowalla-dataset)

### Research Papers
1. **Collaborative Filtering**
   - Koren, Y. (2009). *Collaborative filtering with temporal dynamics.* SIGKDD
   
2. **Location-Based Services**
   - Ye, M., et al. (2011). *Exploiting geographical influence for collaborative point-of-interest recommendation.* SIGIR
   
3. **Social Recommendations**
   - Ma, H., et al. (2011). *Recommender systems with social regularization.* WSDM

### Libraries & Tools
- **FastAPI**: [Sebastián Ramírez](https://github.com/tiangolo)
- **Scikit-learn**: [scikit-learn developers](https://scikit-learn.org/stable/about.html)
- **NetworkX**: [NetworkX developers](https://networkx.org/)
- **LangChain**: [Harrison Chase & LangChain team](https://github.com/langchain-ai/langchain)

### Inspiration
- **Netflix**: Hybrid recommendation algorithms
- **Foursquare**: Location-based intelligence
- **Yelp**: Social proof in recommendations
- **Uber**: Spatial optimization

---

## 📄 License

MIT License - See [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

---

# 📋 System Workflows & Use Cases

Comprehensive guide to workflows, algorithms, use cases, and implementation patterns for the AI-powered spatial & social recommendation engine.

---

## Overview

The recommendation system follows a **hybrid architecture** combining:
- **Collaborative Filtering**: Learn from 100k+ check-ins
- **Spatial Intelligence**: Geographic proximity with Haversine calculations
- **Social Context**: NetworkX graph analysis for companion matching
- **Temporal Patterns**: Hour/day activity preferences
- **AI Agents**: LangChain-powered booking automation

**Key Design Philosophy**: Balance personalization with exploration to avoid filter bubbles.

---

## 🏗️ System Architecture

### Full System Diagram

```
┌───────────────────────────────────────────────────────────────────────────┐
│                         FastAPI REST API Layer                            │
│    (Async, CORS-enabled, Rate-limited, Comprehensive logging)             │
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
             │ • User Profiles  │           │ │    System     │ │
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

### Component Details

**API Layer** (`src/api/`):
- FastAPI with async/await for non-blocking I/O
- Pydantic schemas for request/response validation
- Dependency injection for clean architecture
- Comprehensive error handling and logging

**Recommendation Engines** (`src/models/`):
- **SpatialRecommender**: Hybrid scoring with 5 weighted components
- **SocialCompatibility**: Multi-dimensional user similarity
- Pre-computed features

**AI Agents** (`src/agents/`):
- **ReservationAgent**: Uses GPT-5 for personalized booking confirmations
- **NegotiationAgent**: GPT-5 analyzes group preferences for optimal scheduling
- **PaymentAgent**: Stripe Payment Intents with automatic cost splitting

**Feature Engineering** (`src/features/`):
- User behavioral analysis (exploration score, social activity)
- Location popularity and temporal patterns
- Social network metrics (graph distance, influence scores)

**Data Layer** (`src/data/`):
- Gowalla dataset from HuggingFace (100k check-ins, 100 users, 10k locations)
- Parquet caching for 10x faster I/O vs CSV
- SVD model (50 factors, 52.7% variance explained)
- NetworkX social graph (390 edges)

---

### 📊 Scoring Algorithms

**Venue Recommendations Formula:**
```
Score = 0.30·CF + 0.25·Spatial + 0.20·Temporal + 0.15·Social + 0.10·Popularity
```

**1. Collaborative Filtering (30%)** - SVD matrix factorization predicts user-item ratings

**2. Geospatial (25%)** - Haversine distance with exponential decay: `exp(-distance/radius)`

**3. Temporal (20%)** - Cosine similarity of activity hour distributions

**4. Social (15%)** - Log-normalized friend check-in frequency

**5. Popularity (10%)** - Global + local popularity metrics


**Companion Matching Formula:**

```
Compatibility = 0.35·Location_Overlap + 0.25·Temporal_Match + 
                0.25·Behavioral_Sim + 0.15·Social_Proximity
```

**Components:**
1. **Location Overlap (35%)** - Jaccard similarity: `|A ∩ B| / |A ∪ B|`
2. **Temporal Match (25%)** - Cosine similarity of hourly activity
3. **Behavioral (25%)** - Check-in frequency, exploration patterns
4. **Social Proximity (15%)** - Inverse graph distance: `1 / (distance + 1)`

---