from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from motor.motor_asyncio import AsyncIOMotorClient
import os
from datetime import datetime, timezone
import uuid
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
from dotenv import load_dotenv
import asyncio

# Load environment variables
load_dotenv()

app = FastAPI(title="Enhanced Travel Destination Recommendation API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database setup
client = AsyncIOMotorClient(os.environ.get('MONGO_URL'))
db = client.travel_recommender

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Pydantic models
class TransportOption(BaseModel):
    mode: str  # "flight", "train", "bus"
    provider: str
    price: int
    duration: str
    booking_url: str
    departure: str
    arrival: str

class HotelOption(BaseModel):
    name: str
    price_per_night: int
    rating: float
    amenities: List[str]
    booking_url: str
    image_url: str

class BudgetBreakdown(BaseModel):
    transport: int
    accommodation: int
    food: int
    activities: int
    total: int

class Destination(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    country: str
    description: str
    activities: List[str]
    climate: str
    budget_range: str  # "low", "medium", "high"
    best_time_to_visit: str
    image_url: str
    rating: float = Field(ge=0, le=5)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    # New enhanced fields
    avg_cost_per_day: int = 0
    transport_options: List[TransportOption] = []
    hotel_options: List[HotelOption] = []
    nearby_attractions: List[str] = []
    local_cuisine: List[str] = []
    weather_info: str = ""

class EnhancedRecommendationQuery(BaseModel):
    query: str
    budget_filter: Optional[str] = None
    climate_filter: Optional[str] = None
    activity_filter: Optional[List[str]] = None
    max_results: int = Field(default=5, ge=1, le=20)
    
    # New fields
    total_budget: Optional[int] = None
    duration_days: Optional[int] = None
    departure_city: Optional[str] = None
    travel_style: Optional[str] = None  # "budget", "luxury", "adventure", "cultural"

class EnhancedRecommendationResponse(BaseModel):
    destination: Destination
    similarity_score: float
    match_reasons: List[str]
    budget_breakdown: Optional[BudgetBreakdown] = None
    ai_insights: Optional[str] = None

class QueryHistory(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    query: str
    recommendations: List[EnhancedRecommendationResponse]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

# NLP preprocessing class
class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for better matching"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and numbers
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return ' '.join(tokens)

# Global preprocessor and vectorizer
preprocessor = TextPreprocessor()
vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))

# Enhanced travel destinations data with transport and hotel options
ENHANCED_DESTINATIONS = [
    # Indian Destinations
    {
        "name": "Delhi",
        "country": "India",
        "description": "India's capital city with rich history, Red Fort, India Gate, Qutub Minar, bustling markets, street food, Mughal architecture, museums, cultural heritage, modern shopping malls, diverse cuisine, historical monuments",
        "activities": ["historical tours", "museum visits", "street food tours", "shopping", "cultural experiences", "photography", "heritage walks"],
        "climate": "continental",
        "budget_range": "low",
        "best_time_to_visit": "October to March",
        "image_url": "https://images.unsplash.com/photo-1587474260584-136574528ed5?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.2,
        "avg_cost_per_day": 2000,
        "nearby_attractions": ["Red Fort", "India Gate", "Lotus Temple", "Akshardham", "Chandni Chowk"],
        "local_cuisine": ["Butter Chicken", "Chole Bhature", "Paranthe", "Lassi", "Kebabs"],
        "weather_info": "Hot summers, pleasant winters, monsoon July-September",
        "transport_options": [
            {"mode": "flight", "provider": "IndiGo", "price": 4500, "duration": "2h", "booking_url": "https://www.goindigo.in", "departure": "Mumbai", "arrival": "Delhi"},
            {"mode": "train", "provider": "Indian Railways", "price": 1200, "duration": "16h", "booking_url": "https://www.irctc.co.in", "departure": "Mumbai", "arrival": "Delhi"},
            {"mode": "bus", "provider": "RedBus", "price": 800, "duration": "20h", "booking_url": "https://www.redbus.in", "departure": "Mumbai", "arrival": "Delhi"}
        ],
        "hotel_options": [
            {"name": "Hotel Delhi Heights", "price_per_night": 2500, "rating": 4.2, "amenities": ["WiFi", "AC", "Restaurant"], "booking_url": "https://www.makemytrip.com", "image_url": "https://images.unsplash.com/photo-1566073771259-6a8506099945?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"},
            {"name": "Budget Inn Delhi", "price_per_night": 1200, "rating": 3.8, "amenities": ["WiFi", "AC"], "booking_url": "https://www.oyo.com", "image_url": "https://images.unsplash.com/photo-1551882547-ff40c63fe5fa?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"}
        ]
    },
    {
        "name": "Agra",
        "country": "India", 
        "description": "Home to the iconic Taj Mahal, one of the Seven Wonders of the World, Agra Fort, Mughal architecture, historical significance, UNESCO World Heritage sites, marble inlay work, romantic destination, cultural tours",
        "activities": ["historical tours", "photography", "cultural experiences", "architecture viewing", "romantic experiences", "heritage walks", "museum visits"],
        "climate": "continental",
        "budget_range": "low",
        "best_time_to_visit": "October to March",
        "image_url": "https://images.unsplash.com/photo-1564507592333-c60657eea523?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.8,
        "avg_cost_per_day": 1800,
        "nearby_attractions": ["Taj Mahal", "Agra Fort", "Itimad-ud-Daulah", "Mehtab Bagh", "Fatehpur Sikri"],
        "local_cuisine": ["Petha", "Mughlai Cuisine", "Bedai", "Jalebi", "Dalmoth"],
        "weather_info": "Hot summers, cool winters, avoid monsoon for sightseeing",
        "transport_options": [
            {"mode": "train", "provider": "Indian Railways", "price": 500, "duration": "3h", "booking_url": "https://www.irctc.co.in", "departure": "Delhi", "arrival": "Agra"},
            {"mode": "bus", "provider": "UPSRTC", "price": 300, "duration": "4h", "booking_url": "https://www.redbus.in", "departure": "Delhi", "arrival": "Agra"},
            {"mode": "car", "provider": "Self Drive", "price": 1200, "duration": "3h", "booking_url": "https://www.zoomcar.com", "departure": "Delhi", "arrival": "Agra"}
        ],
        "hotel_options": [
            {"name": "Taj View Hotel", "price_per_night": 3500, "rating": 4.5, "amenities": ["Taj View", "Restaurant", "Pool"], "booking_url": "https://www.makemytrip.com", "image_url": "https://images.unsplash.com/photo-1551882547-ff40c63fe5fa?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"},
            {"name": "Agra Heritage", "price_per_night": 1800, "rating": 4.0, "amenities": ["WiFi", "AC", "Restaurant"], "booking_url": "https://www.booking.com", "image_url": "https://images.unsplash.com/photo-1566073771259-6a8506099945?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"}
        ]
    },
    {
        "name": "Mumbai",
        "country": "India",
        "description": "Financial capital of India, Bollywood film industry, Gateway of India, Marine Drive, street food paradise, business hub, vibrant nightlife, colonial architecture, bustling markets, cosmopolitan culture",
        "activities": ["city tours", "food experiences", "nightlife", "shopping", "business activities", "cultural tours", "beach visits"],
        "climate": "tropical",
        "budget_range": "medium",
        "best_time_to_visit": "November to February",
        "image_url": "https://images.unsplash.com/photo-1566552881560-0be862a7c445?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.4,
        "avg_cost_per_day": 3000,
        "nearby_attractions": ["Gateway of India", "Marine Drive", "Elephanta Caves", "Juhu Beach", "Film City"],
        "local_cuisine": ["Vada Pav", "Pav Bhaji", "Bhel Puri", "Misal Pav", "Solkadhi"],
        "weather_info": "Humid tropical climate, monsoon June-September",
        "transport_options": [
            {"mode": "flight", "provider": "Air India", "price": 3500, "duration": "1.5h", "booking_url": "https://www.airindia.in", "departure": "Delhi", "arrival": "Mumbai"},
            {"mode": "train", "provider": "Indian Railways", "price": 1500, "duration": "16h", "booking_url": "https://www.irctc.co.in", "departure": "Delhi", "arrival": "Mumbai"},
            {"mode": "bus", "provider": "RedBus", "price": 1200, "duration": "18h", "booking_url": "https://www.redbus.in", "departure": "Delhi", "arrival": "Mumbai"}
        ],
        "hotel_options": [
            {"name": "Marine Plaza Mumbai", "price_per_night": 4500, "rating": 4.3, "amenities": ["Sea View", "Pool", "Gym"], "booking_url": "https://www.makemytrip.com", "image_url": "https://images.unsplash.com/photo-1551882547-ff40c63fe5fa?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"},
            {"name": "Budget Stay Mumbai", "price_per_night": 2000, "rating": 3.9, "amenities": ["WiFi", "AC"], "booking_url": "https://www.oyo.com", "image_url": "https://images.unsplash.com/photo-1566073771259-6a8506099945?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"}
        ]
    },
    {
        "name": "Goa",
        "country": "India",
        "description": "Coastal paradise with beautiful beaches, Portuguese heritage, vibrant nightlife, water sports, beach shacks, flea markets, spice plantations, relaxed atmosphere, party destination, seafood cuisine",
        "activities": ["beach relaxation", "water sports", "nightlife", "cultural tours", "market shopping", "food experiences", "heritage walks"],
        "climate": "tropical",
        "budget_range": "low",
        "best_time_to_visit": "November to February",
        "image_url": "https://images.unsplash.com/photo-1571019613454-1cb2f99b2d8b?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.3,
        "avg_cost_per_day": 2500,
        "nearby_attractions": ["Baga Beach", "Calangute Beach", "Old Goa Churches", "Dudhsagar Falls", "Anjuna Flea Market"],
        "local_cuisine": ["Fish Curry Rice", "Bebinca", "Feni", "Prawn Balchao", "Pork Vindaloo"],
        "weather_info": "Tropical climate, avoid monsoon for beach activities",
        "transport_options": [
            {"mode": "flight", "provider": "SpiceJet", "price": 4000, "duration": "2h", "booking_url": "https://www.spicejet.com", "departure": "Mumbai", "arrival": "Goa"},
            {"mode": "train", "provider": "Konkan Railway", "price": 1000, "duration": "12h", "booking_url": "https://www.irctc.co.in", "departure": "Mumbai", "arrival": "Goa"},
            {"mode": "bus", "provider": "Kadamba Transport", "price": 800, "duration": "14h", "booking_url": "https://www.redbus.in", "departure": "Mumbai", "arrival": "Goa"}
        ],
        "hotel_options": [
            {"name": "Beach Resort Goa", "price_per_night": 3000, "rating": 4.4, "amenities": ["Beach Access", "Pool", "Restaurant"], "booking_url": "https://www.makemytrip.com", "image_url": "https://images.unsplash.com/photo-1551882547-ff40c63fe5fa?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"},
            {"name": "Backpacker Hostel", "price_per_night": 800, "rating": 4.0, "amenities": ["WiFi", "Common Kitchen"], "booking_url": "https://www.hostelworld.com", "image_url": "https://images.unsplash.com/photo-1566073771259-6a8506099945?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"}
        ]
    },
    {
        "name": "Kerala",
        "country": "India",
        "description": "God's Own Country with backwaters, coconut groves, Ayurvedic treatments, houseboat experiences, spice plantations, hill stations, beaches, traditional dance forms, peaceful atmosphere, nature tourism",
        "activities": ["houseboat cruises", "spa treatments", "nature tours", "cultural experiences", "beach relaxation", "trekking", "photography"],
        "climate": "tropical",
        "budget_range": "medium",
        "best_time_to_visit": "September to March",
        "image_url": "https://images.unsplash.com/photo-1602216056096-3b40cc0c9944?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.7,
        "avg_cost_per_day": 3500,
        "nearby_attractions": ["Alleppey Backwaters", "Munnar Hills", "Kochi Fort", "Thekkady Wildlife", "Kovalam Beach"],
        "local_cuisine": ["Kerala Sadya", "Fish Moilee", "Appam", "Puttu", "Coconut Water"],
        "weather_info": "Tropical climate, monsoon June-September ideal for lush greenery",
        "transport_options": [
            {"mode": "flight", "provider": "IndiGo", "price": 5000, "duration": "2.5h", "booking_url": "https://www.goindigo.in", "departure": "Mumbai", "arrival": "Kochi"},
            {"mode": "train", "provider": "Indian Railways", "price": 1800, "duration": "24h", "booking_url": "https://www.irctc.co.in", "departure": "Mumbai", "arrival": "Kochi"},
            {"mode": "bus", "provider": "KSRTC", "price": 1500, "duration": "20h", "booking_url": "https://www.redbus.in", "departure": "Mumbai", "arrival": "Kochi"}
        ],
        "hotel_options": [
            {"name": "Backwater Resort", "price_per_night": 5000, "rating": 4.6, "amenities": ["Lake View", "Ayurveda Spa", "Restaurant"], "booking_url": "https://www.makemytrip.com", "image_url": "https://images.unsplash.com/photo-1551882547-ff40c63fe5fa?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"},
            {"name": "Heritage Homestay", "price_per_night": 2500, "rating": 4.3, "amenities": ["Traditional Food", "Garden", "Cultural Shows"], "booking_url": "https://www.airbnb.com", "image_url": "https://images.unsplash.com/photo-1566073771259-6a8506099945?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"}
        ]
    },
    # International Destinations
    {
        "name": "Dubai, UAE",
        "country": "UAE",
        "description": "Modern luxury city with skyscrapers, shopping malls, desert safari, luxury hotels, artificial islands, theme parks, business hub, fine dining, architectural marvels, entertainment",
        "activities": ["shopping", "desert safari", "skyscraper visits", "luxury experiences", "theme parks", "fine dining", "business activities"],
        "climate": "desert",
        "budget_range": "high",
        "best_time_to_visit": "November to March",
        "image_url": "https://images.unsplash.com/photo-1512453979798-5ea266f8880c?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.5,
        "avg_cost_per_day": 8000,
        "nearby_attractions": ["Burj Khalifa", "Dubai Mall", "Palm Jumeirah", "Dubai Fountain", "Gold Souk"],
        "local_cuisine": ["Shawarma", "Hummus", "Mansaf", "Kunafa", "Arabic Coffee"],
        "weather_info": "Hot desert climate, pleasant winters",
        "transport_options": [
            {"mode": "flight", "provider": "Emirates", "price": 25000, "duration": "3h", "booking_url": "https://www.emirates.com", "departure": "Mumbai", "arrival": "Dubai"},
            {"mode": "flight", "provider": "Air India Express", "price": 18000, "duration": "3.5h", "booking_url": "https://www.airindiaexpress.in", "departure": "Mumbai", "arrival": "Dubai"}
        ],
        "hotel_options": [
            {"name": "Luxury Dubai Resort", "price_per_night": 15000, "rating": 4.8, "amenities": ["Pool", "Spa", "Multiple Restaurants"], "booking_url": "https://www.booking.com", "image_url": "https://images.unsplash.com/photo-1551882547-ff40c63fe5fa?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"},
            {"name": "Budget Hotel Dubai", "price_per_night": 6000, "rating": 4.0, "amenities": ["WiFi", "AC", "Metro Access"], "booking_url": "https://www.agoda.com", "image_url": "https://images.unsplash.com/photo-1566073771259-6a8506099945?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"}
        ]
    },
    {
        "name": "Thailand",
        "country": "Thailand",
        "description": "Land of smiles with tropical beaches, ancient temples, floating markets, Thai cuisine, elephant sanctuaries, island hopping, massage therapy, vibrant street life, cultural experiences",
        "activities": ["beach relaxation", "temple visits", "food experiences", "cultural tours", "island hopping", "spa treatments", "adventure sports"],
        "climate": "tropical",
        "budget_range": "low",
        "best_time_to_visit": "November to April",
        "image_url": "https://images.unsplash.com/photo-1552465011-b4e21bf6e79a?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.6,
        "avg_cost_per_day": 2000,
        "nearby_attractions": ["Grand Palace Bangkok", "Phi Phi Islands", "Chatuchak Market", "Ayutthaya", "Floating Markets"],
        "local_cuisine": ["Pad Thai", "Tom Yum", "Green Curry", "Mango Sticky Rice", "Som Tam"],
        "weather_info": "Tropical climate, avoid monsoon season for outdoor activities",
        "transport_options": [
            {"mode": "flight", "provider": "Thai Airways", "price": 20000, "duration": "4h", "booking_url": "https://www.thaiairways.com", "departure": "Delhi", "arrival": "Bangkok"},
            {"mode": "flight", "provider": "IndiGo", "price": 15000, "duration": "4.5h", "booking_url": "https://www.goindigo.in", "departure": "Delhi", "arrival": "Bangkok"}
        ],
        "hotel_options": [
            {"name": "Bangkok Riverside", "price_per_night": 3000, "rating": 4.4, "amenities": ["River View", "Pool", "Thai Spa"], "booking_url": "https://www.agoda.com", "image_url": "https://images.unsplash.com/photo-1551882547-ff40c63fe5fa?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"},
            {"name": "Backpacker Inn", "price_per_night": 800, "rating": 4.1, "amenities": ["WiFi", "Common Area", "Tours"], "booking_url": "https://www.hostelworld.com", "image_url": "https://images.unsplash.com/photo-1566073771259-6a8506099945?ixlib=rb-4.0.3&auto=format&fit=crop&w=400&q=80"}
        ]
    }
]

# AI Chat Integration
try:
    from emergentintegrations.llm.chat import LlmChat, UserMessage
    AI_ENABLED = True
    print("✅ AI integration loaded successfully")
except ImportError:
    AI_ENABLED = False
    print("❌ AI integration not available")

@app.on_event("startup")
async def startup_event():
    """Initialize database with enhanced sample data"""
    try:
        # Install emergentintegrations if not available
        if not AI_ENABLED:
            import subprocess
            subprocess.run([
                "pip", "install", "emergentintegrations", 
                "--extra-index-url", "https://d33sy5i8bnduwe.cloudfront.net/simple/"
            ])
        
        # Check if destinations already exist
        existing_count = await db.destinations.count_documents({})
        
        # If we have less than expected destinations, refresh the data
        if existing_count < len(ENHANCED_DESTINATIONS):
            # Clear existing destinations
            await db.destinations.delete_many({})
            print(f"Cleared {existing_count} existing destinations")
            
            # Insert enhanced destinations
            destinations_with_ids = []
            for dest_data in ENHANCED_DESTINATIONS:
                dest_dict = dest_data.copy()
                dest_dict['id'] = str(uuid.uuid4())
                dest_dict['created_at'] = datetime.now(timezone.utc)
                destinations_with_ids.append(dest_dict)
            
            await db.destinations.insert_many(destinations_with_ids)
            print(f"Inserted {len(destinations_with_ids)} enhanced destinations")
        else:
            print(f"Found {existing_count} existing destinations")
        
        # Initialize TF-IDF vectorizer with all destinations
        await initialize_vectorizer()
        
    except Exception as e:
        print(f"Error during startup: {e}")

async def initialize_vectorizer():
    """Initialize TF-IDF vectorizer with existing destinations"""
    global destinations_corpus
    destinations = await db.destinations.find().to_list(length=None)
    
    # Create corpus for TF-IDF
    destinations_corpus = []
    for dest in destinations:
        # Combine all relevant text fields including new fields
        text_content = f"{dest['description']} {' '.join(dest['activities'])} {dest['climate']} {dest['country']}"
        if 'nearby_attractions' in dest:
            text_content += f" {' '.join(dest.get('nearby_attractions', []))}"
        if 'local_cuisine' in dest:
            text_content += f" {' '.join(dest.get('local_cuisine', []))}"
        
        processed_text = preprocessor.preprocess_text(text_content)
        destinations_corpus.append(processed_text)
    
    if destinations_corpus:
        vectorizer.fit(destinations_corpus)
    
    print(f"Initialized vectorizer with {len(destinations_corpus)} destinations")

class EnhancedRecommendationEngine:
    @staticmethod
    async def get_enhanced_recommendations(query: EnhancedRecommendationQuery) -> List[EnhancedRecommendationResponse]:
        """Get enhanced travel recommendations with AI insights and budget planning"""
        try:
            # Get all destinations from database
            destinations = await db.destinations.find().to_list(length=None)
            
            if not destinations:
                return []
            
            # Preprocess user query
            processed_query = preprocessor.preprocess_text(query.query)
            
            # Apply filters first
            filtered_destinations = EnhancedRecommendationEngine._apply_filters(
                destinations, query.budget_filter, query.climate_filter, query.activity_filter
            )
            
            if not filtered_destinations:
                return []
            
            # Calculate similarities
            recommendations = EnhancedRecommendationEngine._calculate_similarities(
                processed_query, filtered_destinations
            )
            
            # Add budget breakdown and AI insights
            for rec in recommendations:
                rec.budget_breakdown = EnhancedRecommendationEngine._calculate_budget_breakdown(
                    rec.destination, query.total_budget, query.duration_days
                )
                
                # Get AI insights if available
                if AI_ENABLED:
                    rec.ai_insights = await EnhancedRecommendationEngine._get_ai_insights(
                        query.query, rec.destination, query.travel_style
                    )
            
            # Sort by similarity score and return top results
            recommendations.sort(key=lambda x: x.similarity_score, reverse=True)
            return recommendations[:query.max_results]
            
        except Exception as e:
            print(f"Error in get_enhanced_recommendations: {e}")
            return []
    
    @staticmethod
    def _apply_filters(destinations: List[Dict], budget_filter: Optional[str], 
                      climate_filter: Optional[str], activity_filter: Optional[List[str]]) -> List[Dict]:
        """Apply user filters to destinations"""
        filtered = destinations
        
        if budget_filter:
            filtered = [d for d in filtered if d['budget_range'] == budget_filter]
        
        if climate_filter:
            filtered = [d for d in filtered if d['climate'] == climate_filter]
        
        if activity_filter:
            filtered = [d for d in filtered 
                       if any(activity in d['activities'] for activity in activity_filter)]
        
        return filtered
    
    @staticmethod
    def _calculate_similarities(query: str, destinations: List[Dict]) -> List[EnhancedRecommendationResponse]:
        """Calculate similarity scores using TF-IDF and cosine similarity"""
        recommendations = []
        
        try:
            # Create corpus for current destinations
            dest_texts = []
            for dest in destinations:
                text_content = f"{dest['description']} {' '.join(dest['activities'])} {dest['climate']} {dest['country']}"
                if 'nearby_attractions' in dest:
                    text_content += f" {' '.join(dest.get('nearby_attractions', []))}"
                if 'local_cuisine' in dest:
                    text_content += f" {' '.join(dest.get('local_cuisine', []))}"
                
                processed_text = preprocessor.preprocess_text(text_content)
                dest_texts.append(processed_text)
            
            # Add query to corpus
            all_texts = dest_texts + [query]
            
            # Transform texts to TF-IDF vectors
            tfidf_matrix = vectorizer.transform(all_texts)
            
            # Calculate cosine similarities between query and destinations
            query_vector = tfidf_matrix[-1]  # Last vector is the query
            dest_vectors = tfidf_matrix[:-1]  # All except the last are destinations
            
            similarities = cosine_similarity(query_vector, dest_vectors).flatten()
            
            # Create recommendation responses
            for i, dest in enumerate(destinations):
                similarity_score = float(similarities[i])
                
                # Generate match reasons based on keyword overlap
                match_reasons = EnhancedRecommendationEngine._generate_match_reasons(query, dest)
                
                # Create destination object
                destination = Destination(**dest)
                
                recommendations.append(EnhancedRecommendationResponse(
                    destination=destination,
                    similarity_score=similarity_score,
                    match_reasons=match_reasons
                ))
        
        except Exception as e:
            print(f"Error calculating similarities: {e}")
        
        return recommendations
    
    @staticmethod
    def _generate_match_reasons(query: str, destination: Dict) -> List[str]:
        """Generate reasons why this destination matches the query"""
        reasons = []
        query_words = set(preprocessor.preprocess_text(query).split())
        
        # Check for matches in different fields
        desc_words = set(preprocessor.preprocess_text(destination['description']).split())
        activity_words = set(' '.join(destination['activities']).lower().split())
        
        common_desc = query_words.intersection(desc_words)
        common_activities = query_words.intersection(activity_words)
        
        if common_desc:
            reasons.append(f"Matches your interests: {', '.join(list(common_desc)[:3])}")
        
        if common_activities:
            reasons.append(f"Offers activities you mentioned: {', '.join(list(common_activities)[:3])}")
        
        if destination['climate'].lower() in query.lower():
            reasons.append(f"Perfect {destination['climate']} climate")
        
        if destination['budget_range'] == 'low' and any(word in query.lower() for word in ['budget', 'cheap', 'affordable']):
            reasons.append("Budget-friendly destination")
        
        if not reasons:
            reasons.append("General compatibility with your preferences")
        
        return reasons[:3]  # Limit to 3 reasons
    
    @staticmethod
    def _calculate_budget_breakdown(destination: Destination, total_budget: Optional[int], duration_days: Optional[int]) -> Optional[BudgetBreakdown]:
        """Calculate budget breakdown for the destination"""
        if not total_budget or not duration_days:
            return None
        
        try:
            # Base daily cost from destination
            daily_cost = destination.avg_cost_per_day
            
            # Calculate breakdown percentages
            transport_cost = min(total_budget * 0.3, 10000)  # 30% or max 10k
            accommodation_cost = daily_cost * duration_days * 0.4  # 40% of daily cost
            food_cost = daily_cost * duration_days * 0.3  # 30% of daily cost
            activities_cost = total_budget - transport_cost - accommodation_cost - food_cost
            
            # Ensure positive values
            activities_cost = max(activities_cost, total_budget * 0.2)
            
            return BudgetBreakdown(
                transport=int(transport_cost),
                accommodation=int(accommodation_cost),
                food=int(food_cost),
                activities=int(activities_cost),
                total=total_budget
            )
        except Exception as e:
            print(f"Error calculating budget breakdown: {e}")
            return None
    
    @staticmethod
    async def _get_ai_insights(query: str, destination: Destination, travel_style: Optional[str]) -> Optional[str]:
        """Get AI-powered insights about the destination"""
        if not AI_ENABLED:
            return None
        
        try:
            # Initialize AI chat
            chat = LlmChat(
                api_key=os.environ.get('EMERGENT_LLM_KEY', 'sk-emergent-0AdEd34E0B0Ae0e946'),
                session_id=f"travel-{destination.id}",
                system_message="You are a knowledgeable travel advisor. Provide concise, helpful insights about destinations based on user queries."
            ).with_model("openai", "gpt-4o-mini")
            
            # Create prompt for AI insights
            prompt = f"""
            User Query: "{query}"
            Destination: {destination.name}, {destination.country}
            Travel Style: {travel_style or 'general'}
            
            Provide 2-3 personalized travel insights for this destination based on the user's query. 
            Focus on practical tips, hidden gems, or unique experiences. Keep it under 150 words.
            """
            
            user_message = UserMessage(text=prompt)
            response = await chat.send_message(user_message)
            
            return response.strip() if response else None
            
        except Exception as e:
            print(f"Error getting AI insights: {e}")
            return None

# API Routes
@app.get("/api/destinations", response_model=List[Destination])
async def get_all_destinations():
    """Get all available destinations with enhanced information"""
    destinations = await db.destinations.find().to_list(length=None)
    return [Destination(**dest) for dest in destinations]

@app.post("/api/recommendations", response_model=List[EnhancedRecommendationResponse])
async def get_enhanced_recommendations(query: EnhancedRecommendationQuery):
    """Get enhanced travel recommendations with AI insights and budget planning"""
    try:
        recommendations = await EnhancedRecommendationEngine.get_enhanced_recommendations(query)
        
        # Save query to history
        query_history = QueryHistory(
            user_id="anonymous",
            query=query.query,
            recommendations=recommendations
        )
        
        await db.query_history.insert_one(query_history.dict())
        
        return recommendations
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting recommendations: {str(e)}")

# Legacy endpoint for compatibility
@app.post("/api/recommendations-legacy")
async def get_recommendations_legacy(query: dict):
    """Legacy endpoint for backward compatibility"""
    enhanced_query = EnhancedRecommendationQuery(**query)
    return await get_enhanced_recommendations(enhanced_query)

@app.get("/api/destinations/{destination_id}", response_model=Destination)
async def get_destination_details(destination_id: str):
    """Get detailed information about a specific destination"""
    destination = await db.destinations.find_one({"id": destination_id})
    
    if not destination:
        raise HTTPException(status_code=404, detail="Destination not found")
    
    return Destination(**destination)

@app.get("/api/popular-queries")
async def get_popular_queries():
    """Get popular search queries for suggestions"""
    popular_queries = [
        "Delhi historical places and monuments",
        "Agra Taj Mahal romantic trip",
        "Goa beach vacation under 15000",
        "Kerala backwaters and Ayurveda",
        "Mumbai business trip with nightlife",
        "Dubai luxury shopping and desert safari",
        "Thailand budget backpacking adventure",
        "Romantic honeymoon destination with luxury resorts"
    ]
    
    return {"popular_queries": popular_queries}

@app.get("/api/budget-planner/{destination_name}")
async def get_budget_planner(destination_name: str, days: int = 3, budget: int = 15000):
    """Get detailed budget breakdown for a destination"""
    destination = await db.destinations.find_one({"name": {"$regex": destination_name, "$options": "i"}})
    
    if not destination:
        raise HTTPException(status_code=404, detail="Destination not found")
    
    # Calculate detailed budget breakdown
    transport_cost = min(budget * 0.35, 15000)
    accommodation_cost = destination.get('avg_cost_per_day', 2000) * 0.4 * days
    food_cost = destination.get('avg_cost_per_day', 2000) * 0.3 * days
    activities_cost = budget - transport_cost - accommodation_cost - food_cost
    
    return {
        "destination": destination['name'],
        "duration_days": days,
        "total_budget": budget,
        "breakdown": {
            "transport": int(transport_cost),
            "accommodation": int(accommodation_cost),
            "food": int(food_cost),
            "activities": int(max(activities_cost, budget * 0.2)),
            "daily_average": int(budget / days)
        },
        "transport_options": destination.get('transport_options', []),
        "hotel_options": destination.get('hotel_options', []),
        "cost_saving_tips": [
            "Book flights 2-3 months in advance for better deals",
            "Consider staying in budget hotels or hostels",
            "Try local street food and restaurants",
            "Use public transport when possible",
            "Look for group discounts on activities"
        ]
    }

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "service": "Enhanced Travel Recommendation API",
        "ai_enabled": AI_ENABLED,
        "features": ["Budget Planning", "Transport Options", "Hotel Recommendations", "AI Insights"]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)