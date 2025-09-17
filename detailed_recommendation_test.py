#!/usr/bin/env python3
"""
Detailed recommendation engine testing to verify match quality and reasons
"""

import requests
import json

BACKEND_URL = "https://trip-recommender.preview.emergentagent.com/api"

def test_recommendation_quality():
    """Test recommendation quality and match reasons"""
    
    test_cases = [
        {
            "query": "peaceful beach vacation with water sports",
            "expected_destinations": ["Bali", "Maldives", "Goa"],
            "expected_activities": ["surfing", "snorkeling", "diving", "water sports"]
        },
        {
            "query": "historical places with cultural significance",
            "expected_destinations": ["Rome", "Tokyo", "Machu Picchu"],
            "expected_keywords": ["historical", "cultural", "ancient", "heritage"]
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🔍 TEST CASE {i}: {test_case['query']}")
        print("=" * 60)
        
        payload = {
            "query": test_case["query"],
            "max_results": 3
        }
        
        response = requests.post(f"{BACKEND_URL}/recommendations", json=payload, timeout=15)
        
        if response.status_code == 200:
            recommendations = response.json()
            
            print(f"Got {len(recommendations)} recommendations:")
            
            for j, rec in enumerate(recommendations, 1):
                dest = rec["destination"]
                score = rec["similarity_score"]
                reasons = rec["match_reasons"]
                
                print(f"\n{j}. {dest['name']} (Score: {score:.3f})")
                print(f"   Country: {dest['country']}")
                print(f"   Climate: {dest['climate']}")
                print(f"   Budget: {dest['budget_range']}")
                print(f"   Activities: {', '.join(dest['activities'][:5])}")
                print(f"   Match Reasons: {', '.join(reasons)}")
                
                # Check if description contains relevant keywords
                desc_lower = dest['description'].lower()
                query_words = test_case['query'].lower().split()
                matching_words = [word for word in query_words if word in desc_lower]
                if matching_words:
                    print(f"   Keyword Matches: {', '.join(matching_words)}")
        else:
            print(f"❌ Request failed: HTTP {response.status_code}")

if __name__ == "__main__":
    test_recommendation_quality()