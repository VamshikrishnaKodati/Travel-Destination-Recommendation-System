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

# Load environment variables
load_dotenv()

app = FastAPI(title="Travel Destination Recommendation API")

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

class RecommendationQuery(BaseModel):
    query: str
    budget_filter: Optional[str] = None  # "low", "medium", "high"
    climate_filter: Optional[str] = None
    activity_filter: Optional[List[str]] = None
    max_results: int = Field(default=5, ge=1, le=20)

class RecommendationResponse(BaseModel):
    destination: Destination
    similarity_score: float
    match_reasons: List[str]

class QueryHistory(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    query: str
    recommendations: List[RecommendationResponse]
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

# Sample travel destinations data
SAMPLE_DESTINATIONS = [
    # Indian Destinations (Popular domestic travel)
    {
        "name": "Delhi",
        "country": "India",
        "description": "India's capital city with rich history, Red Fort, India Gate, Qutub Minar, bustling markets, street food, Mughal architecture, museums, cultural heritage, modern shopping malls, diverse cuisine, historical monuments",
        "activities": ["historical tours", "museum visits", "street food tours", "shopping", "cultural experiences", "photography", "heritage walks"],
        "climate": "continental",
        "budget_range": "low",
        "best_time_to_visit": "October to March",
        "image_url": "https://images.unsplash.com/photo-1587474260584-136574528ed5?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.2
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
        "rating": 4.8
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
        "rating": 4.4
    },
    {
        "name": "Jaipur",
        "country": "India",
        "description": "Pink City with magnificent palaces, Hawa Mahal, Amber Fort, City Palace, vibrant bazaars, Rajasthani culture, traditional handicrafts, desert experiences, royal heritage, colorful festivals",
        "activities": ["historical tours", "cultural experiences", "shopping", "photography", "heritage walks", "palace visits", "traditional performances"],
        "climate": "desert",
        "budget_range": "low",
        "best_time_to_visit": "November to February",
        "image_url": "https://images.unsplash.com/photo-1599661046827-dacde6910ea4?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.6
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
        "rating": 4.7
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
        "rating": 4.3
    },
    {
        "name": "Bangalore",
        "country": "India",
        "description": "Silicon Valley of India, tech hub, pleasant weather, pub culture, gardens, modern city, startup ecosystem, cosmopolitan lifestyle, nightlife, shopping malls, business destination",
        "activities": ["city tours", "nightlife", "shopping", "business activities", "food experiences", "technology tours", "garden visits"],
        "climate": "temperate",
        "budget_range": "medium",
        "best_time_to_visit": "October to February",
        "image_url": "https://images.unsplash.com/photo-1570168007204-dfb528c6958f?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.1
    },
    {
        "name": "Udaipur",
        "country": "India",
        "description": "City of Lakes with magnificent palaces, Lake Pichola, City Palace, romantic boat rides, luxury heritage hotels, Rajasthani architecture, sunset views, royal experiences, traditional culture",
        "activities": ["boat tours", "palace visits", "romantic experiences", "photography", "heritage walks", "cultural tours", "luxury experiences"],
        "climate": "desert",
        "budget_range": "medium",
        "best_time_to_visit": "September to March",
        "image_url": "https://images.unsplash.com/photo-1578662996442-48f60103fc96?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.8
    },
    
    # International Destinations
    {
        "name": "Bali, Indonesia",
        "country": "Indonesia",
        "description": "Tropical paradise with beautiful beaches, ancient temples, lush rice terraces, vibrant culture, spiritual retreats, water sports, surfing, snorkeling, traditional balinese cuisine, art galleries, volcano hiking",
        "activities": ["surfing", "temple visits", "yoga", "snorkeling", "hiking", "cultural tours", "spa treatments"],
        "climate": "tropical",
        "budget_range": "medium",
        "best_time_to_visit": "April to October",
        "image_url": "https://images.unsplash.com/photo-1537953773345-d172ccf13cf1?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.7
    },
    {
        "name": "Dubai, UAE",
        "country": "UAE",
        "description": "Modern luxury city with skyscrapers, shopping malls, desert safari, luxury hotels, artificial islands, theme parks, business hub, fine dining, architectural marvels, entertainment",
        "activities": ["shopping", "desert safari", "skyscraper visits", "luxury experiences", "theme parks", "fine dining", "business activities"],
        "climate": "desert",
        "budget_range": "high",
        "best_time_to_visit": "November to March",
        "image_url": "https://images.unsplash.com/photo-1512453979798-5ea266f8880c?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.5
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
        "rating": 4.6
    },
    {
        "name": "Singapore",
        "country": "Singapore",
        "description": "Modern city-state with Gardens by the Bay, Marina Bay Sands, diverse cuisine, shopping paradise, clean city, multicultural experiences, theme parks, business hub, efficient transport",
        "activities": ["city tours", "shopping", "food experiences", "cultural tours", "theme parks", "business activities", "garden visits"],
        "climate": "tropical",
        "budget_range": "high",
        "best_time_to_visit": "February to April",
        "image_url": "https://images.unsplash.com/photo-1525625293386-3f8f99389edd?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.7
    },
    {
        "name": "Maldives",
        "country": "Maldives",
        "description": "Luxury tropical paradise with crystal clear waters, overwater bungalows, pristine white sand beaches, coral reefs, diving, snorkeling, honeymoon destination, luxury resorts, peaceful retreat",
        "activities": ["diving", "snorkeling", "beach relaxation", "water sports", "romantic experiences", "spa treatments", "sunset cruises"],
        "climate": "tropical",
        "budget_range": "high",
        "best_time_to_visit": "November to April",
        "image_url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.9
    },
    {
        "name": "Nepal Himalayas",
        "country": "Nepal",
        "description": "Mountain adventure with world's highest peaks, trekking, mountaineering, Buddhist monasteries, spiritual journey, adventure sports, breathtaking views, cultural immersion",
        "activities": ["trekking", "mountaineering", "monastery visits", "adventure sports", "photography", "spiritual experiences", "cultural learning"],
        "climate": "mountain",
        "budget_range": "low",
        "best_time_to_visit": "March to May, September to November",
        "image_url": "https://images.unsplash.com/photo-1544735716-392fe2489ffa?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
        "rating": 4.6
    }
]

@app.on_event("startup")
async def startup_event():
    """Initialize database with sample data"""
    try:
        # Check if destinations already exist
        existing_count = await db.destinations.count_documents({})
        
        # If we have less than expected destinations, refresh the data
        if existing_count < len(SAMPLE_DESTINATIONS):
            # Clear existing destinations
            await db.destinations.delete_many({})
            print(f"Cleared {existing_count} existing destinations")
            
            # Insert sample destinations
            destinations_with_ids = []
            for dest_data in SAMPLE_DESTINATIONS:
                dest_dict = dest_data.copy()
                dest_dict['id'] = str(uuid.uuid4())
                dest_dict['created_at'] = datetime.now(timezone.utc)
                destinations_with_ids.append(dest_dict)
            
            await db.destinations.insert_many(destinations_with_ids)
            print(f"Inserted {len(destinations_with_ids)} sample destinations")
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
        # Combine all relevant text fields
        text_content = f"{dest['description']} {' '.join(dest['activities'])} {dest['climate']} {dest['country']}"
        processed_text = preprocessor.preprocess_text(text_content)
        destinations_corpus.append(processed_text)
    
    if destinations_corpus:
        vectorizer.fit(destinations_corpus)
    
    print(f"Initialized vectorizer with {len(destinations_corpus)} destinations")

class RecommendationEngine:
    @staticmethod
    async def get_recommendations(query: RecommendationQuery) -> List[RecommendationResponse]:
        """Get travel recommendations based on user query"""
        try:
            # Get all destinations from database
            destinations = await db.destinations.find().to_list(length=None)
            
            if not destinations:
                return []
            
            # Preprocess user query
            processed_query = preprocessor.preprocess_text(query.query)
            
            # Apply filters first
            filtered_destinations = RecommendationEngine._apply_filters(
                destinations, query.budget_filter, query.climate_filter, query.activity_filter
            )
            
            if not filtered_destinations:
                return []
            
            # Calculate similarities
            recommendations = RecommendationEngine._calculate_similarities(
                processed_query, filtered_destinations
            )
            
            # Sort by similarity score and return top results
            recommendations.sort(key=lambda x: x.similarity_score, reverse=True)
            return recommendations[:query.max_results]
            
        except Exception as e:
            print(f"Error in get_recommendations: {e}")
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
    def _calculate_similarities(query: str, destinations: List[Dict]) -> List[RecommendationResponse]:
        """Calculate similarity scores using TF-IDF and cosine similarity"""
        recommendations = []
        
        try:
            # Create corpus for current destinations
            dest_texts = []
            for dest in destinations:
                text_content = f"{dest['description']} {' '.join(dest['activities'])} {dest['climate']} {dest['country']}"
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
                match_reasons = RecommendationEngine._generate_match_reasons(query, dest)
                
                # Create destination object
                destination = Destination(**dest)
                
                recommendations.append(RecommendationResponse(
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

# API Routes
@app.get("/api/destinations", response_model=List[Destination])
async def get_all_destinations():
    """Get all available destinations"""
    destinations = await db.destinations.find().to_list(length=None)
    return [Destination(**dest) for dest in destinations]

@app.post("/api/recommendations", response_model=List[RecommendationResponse])
async def get_recommendations(query: RecommendationQuery):
    """Get travel recommendations based on user query"""
    try:
        recommendations = await RecommendationEngine.get_recommendations(query)
        
        # Save query to history (optional - for analytics)
        query_history = QueryHistory(
            user_id="anonymous",  # You can implement user authentication later
            query=query.query,
            recommendations=recommendations
        )
        
        await db.query_history.insert_one(query_history.dict())
        
        return recommendations
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting recommendations: {str(e)}")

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
        "peaceful beach vacation with water sports",
        "historical places with cultural significance",
        "budget-friendly mountain adventure",
        "romantic honeymoon destination",
        "modern city with great food",
        "tropical paradise for relaxation",
        "winter destination with snow activities",
        "spiritual journey and meditation retreats"
    ]
    
    return {"popular_queries": popular_queries}

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "Travel Recommendation API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)