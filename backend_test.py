#!/usr/bin/env python3
"""
Backend API Testing for Travel Destination Recommendation System
Tests all backend endpoints and functionality including NLP recommendation engine
"""

import requests
import json
import time
from typing import Dict, List, Any
import uuid

# Backend URL from environment
BACKEND_URL = "https://trip-recommender.preview.emergentagent.com/api"

class TravelAPITester:
    def __init__(self):
        self.base_url = BACKEND_URL
        self.session = requests.Session()
        self.test_results = []
        
    def log_test(self, test_name: str, success: bool, details: str = ""):
        """Log test results"""
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if details:
            print(f"   Details: {details}")
        
        self.test_results.append({
            "test": test_name,
            "success": success,
            "details": details
        })
    
    def test_health_check(self):
        """Test health check endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if data.get("status") == "healthy" and "service" in data:
                    self.log_test("Health Check", True, f"Status: {data['status']}")
                    return True
                else:
                    self.log_test("Health Check", False, f"Invalid response format: {data}")
                    return False
            else:
                self.log_test("Health Check", False, f"HTTP {response.status_code}: {response.text}")
                return False
                
        except Exception as e:
            self.log_test("Health Check", False, f"Exception: {str(e)}")
            return False
    
    def test_get_destinations(self):
        """Test get all destinations endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/destinations", timeout=15)
            
            if response.status_code == 200:
                destinations = response.json()
                
                if isinstance(destinations, list) and len(destinations) >= 10:
                    # Validate destination structure
                    sample_dest = destinations[0]
                    required_fields = ['id', 'name', 'country', 'description', 'activities', 
                                     'climate', 'budget_range', 'best_time_to_visit', 
                                     'image_url', 'rating', 'created_at']
                    
                    missing_fields = [field for field in required_fields if field not in sample_dest]
                    
                    if not missing_fields:
                        # Check UUID format
                        try:
                            uuid.UUID(sample_dest['id'])
                            self.log_test("Get All Destinations", True, 
                                        f"Retrieved {len(destinations)} destinations with valid structure")
                            return destinations
                        except ValueError:
                            self.log_test("Get All Destinations", False, 
                                        f"Invalid UUID format in destination ID: {sample_dest['id']}")
                            return None
                    else:
                        self.log_test("Get All Destinations", False, 
                                    f"Missing required fields: {missing_fields}")
                        return None
                else:
                    self.log_test("Get All Destinations", False, 
                                f"Expected at least 10 destinations, got {len(destinations) if isinstance(destinations, list) else 'non-list'}")
                    return None
            else:
                self.log_test("Get All Destinations", False, 
                            f"HTTP {response.status_code}: {response.text}")
                return None
                
        except Exception as e:
            self.log_test("Get All Destinations", False, f"Exception: {str(e)}")
            return None
    
    def test_popular_queries(self):
        """Test popular queries endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/popular-queries", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                if "popular_queries" in data and isinstance(data["popular_queries"], list):
                    queries = data["popular_queries"]
                    if len(queries) >= 4:
                        self.log_test("Popular Queries", True, 
                                    f"Retrieved {len(queries)} popular queries")
                        return queries
                    else:
                        self.log_test("Popular Queries", False, 
                                    f"Expected at least 4 queries, got {len(queries)}")
                        return None
                else:
                    self.log_test("Popular Queries", False, 
                                f"Invalid response format: {data}")
                    return None
            else:
                self.log_test("Popular Queries", False, 
                            f"HTTP {response.status_code}: {response.text}")
                return None
                
        except Exception as e:
            self.log_test("Popular Queries", False, f"Exception: {str(e)}")
            return None
    
    def test_recommendation_engine(self):
        """Test recommendation engine with various queries"""
        test_queries = [
            {
                "query": "peaceful beach vacation with water sports",
                "expected_activities": ["water sports", "surfing", "snorkeling", "diving"],
                "expected_climate": ["tropical", "mediterranean"]
            },
            {
                "query": "historical places with cultural significance",
                "expected_activities": ["historical tours", "cultural tours", "museum visits"],
                "expected_keywords": ["historical", "cultural", "ancient", "heritage"]
            },
            {
                "query": "budget-friendly mountain adventure",
                "budget_filter": "low",
                "expected_climate": ["mountain"],
                "expected_activities": ["hiking", "trekking", "adventure"]
            },
            {
                "query": "romantic honeymoon destination",
                "expected_activities": ["romantic", "sunset", "spa"],
                "expected_keywords": ["romantic", "luxury", "peaceful"]
            }
        ]
        
        all_passed = True
        
        for i, test_case in enumerate(test_queries):
            try:
                # Prepare request payload
                payload = {
                    "query": test_case["query"],
                    "max_results": 5
                }
                
                if "budget_filter" in test_case:
                    payload["budget_filter"] = test_case["budget_filter"]
                
                response = self.session.post(
                    f"{self.base_url}/recommendations", 
                    json=payload,
                    timeout=20
                )
                
                if response.status_code == 200:
                    recommendations = response.json()
                    
                    if isinstance(recommendations, list) and len(recommendations) > 0:
                        # Validate recommendation structure
                        sample_rec = recommendations[0]
                        required_fields = ['destination', 'similarity_score', 'match_reasons']
                        
                        missing_fields = [field for field in required_fields if field not in sample_rec]
                        
                        if not missing_fields:
                            # Check similarity scores
                            scores = [rec['similarity_score'] for rec in recommendations]
                            if all(0 <= score <= 1 for score in scores):
                                # Check if results are sorted by similarity
                                if scores == sorted(scores, reverse=True):
                                    self.log_test(f"Recommendation Query {i+1}", True, 
                                                f"Query: '{test_case['query']}' - Got {len(recommendations)} results with scores {[round(s, 3) for s in scores]}")
                                else:
                                    self.log_test(f"Recommendation Query {i+1}", False, 
                                                f"Results not sorted by similarity score: {scores}")
                                    all_passed = False
                            else:
                                self.log_test(f"Recommendation Query {i+1}", False, 
                                            f"Invalid similarity scores: {scores}")
                                all_passed = False
                        else:
                            self.log_test(f"Recommendation Query {i+1}", False, 
                                        f"Missing required fields: {missing_fields}")
                            all_passed = False
                    else:
                        self.log_test(f"Recommendation Query {i+1}", False, 
                                    f"No recommendations returned for query: {test_case['query']}")
                        all_passed = False
                else:
                    self.log_test(f"Recommendation Query {i+1}", False, 
                                f"HTTP {response.status_code}: {response.text}")
                    all_passed = False
                    
            except Exception as e:
                self.log_test(f"Recommendation Query {i+1}", False, f"Exception: {str(e)}")
                all_passed = False
        
        return all_passed
    
    def test_recommendation_filters(self):
        """Test recommendation engine with different filters"""
        filter_tests = [
            {
                "query": "beach vacation",
                "budget_filter": "low",
                "name": "Budget Filter Test"
            },
            {
                "query": "tropical destination",
                "climate_filter": "tropical",
                "name": "Climate Filter Test"
            },
            {
                "query": "adventure travel",
                "activity_filter": ["hiking", "trekking"],
                "name": "Activity Filter Test"
            },
            {
                "query": "luxury vacation",
                "budget_filter": "high",
                "climate_filter": "tropical",
                "name": "Combined Filters Test"
            }
        ]
        
        all_passed = True
        
        for test_case in filter_tests:
            try:
                payload = {
                    "query": test_case["query"],
                    "max_results": 10
                }
                
                # Add filters
                if "budget_filter" in test_case:
                    payload["budget_filter"] = test_case["budget_filter"]
                if "climate_filter" in test_case:
                    payload["climate_filter"] = test_case["climate_filter"]
                if "activity_filter" in test_case:
                    payload["activity_filter"] = test_case["activity_filter"]
                
                response = self.session.post(
                    f"{self.base_url}/recommendations",
                    json=payload,
                    timeout=15
                )
                
                if response.status_code == 200:
                    recommendations = response.json()
                    
                    # Verify filters are applied
                    filter_applied = True
                    for rec in recommendations:
                        dest = rec["destination"]
                        
                        if "budget_filter" in test_case:
                            if dest["budget_range"] != test_case["budget_filter"]:
                                filter_applied = False
                                break
                        
                        if "climate_filter" in test_case:
                            if dest["climate"] != test_case["climate_filter"]:
                                filter_applied = False
                                break
                        
                        if "activity_filter" in test_case:
                            if not any(activity in dest["activities"] for activity in test_case["activity_filter"]):
                                filter_applied = False
                                break
                    
                    if filter_applied:
                        self.log_test(test_case["name"], True, 
                                    f"Filters correctly applied, got {len(recommendations)} results")
                    else:
                        self.log_test(test_case["name"], False, 
                                    "Filters not properly applied to results")
                        all_passed = False
                else:
                    self.log_test(test_case["name"], False, 
                                f"HTTP {response.status_code}: {response.text}")
                    all_passed = False
                    
            except Exception as e:
                self.log_test(test_case["name"], False, f"Exception: {str(e)}")
                all_passed = False
        
        return all_passed
    
    def test_edge_cases(self):
        """Test edge cases and error handling"""
        edge_cases = [
            {
                "name": "Empty Query",
                "payload": {"query": ""},
                "should_succeed": True  # Should return some results or handle gracefully
            },
            {
                "name": "Very Long Query",
                "payload": {"query": "I want a destination that has beautiful beaches with crystal clear water and amazing coral reefs for snorkeling and diving, plus great local cuisine and friendly people, preferably somewhere tropical with luxury resorts but not too expensive, maybe with some cultural attractions and historical sites nearby, and good nightlife options for entertainment"},
                "should_succeed": True
            },
            {
                "name": "Invalid Budget Filter",
                "payload": {"query": "beach vacation", "budget_filter": "invalid"},
                "should_succeed": True  # Should ignore invalid filter or handle gracefully
            },
            {
                "name": "Max Results Limit",
                "payload": {"query": "vacation", "max_results": 20},
                "should_succeed": True
            },
            {
                "name": "Zero Max Results",
                "payload": {"query": "vacation", "max_results": 0},
                "should_succeed": False  # Should fail validation
            }
        ]
        
        all_passed = True
        
        for test_case in edge_cases:
            try:
                response = self.session.post(
                    f"{self.base_url}/recommendations",
                    json=test_case["payload"],
                    timeout=15
                )
                
                if test_case["should_succeed"]:
                    if response.status_code == 200:
                        recommendations = response.json()
                        self.log_test(test_case["name"], True, 
                                    f"Handled gracefully, got {len(recommendations) if isinstance(recommendations, list) else 'non-list'} results")
                    else:
                        self.log_test(test_case["name"], False, 
                                    f"Expected success but got HTTP {response.status_code}")
                        all_passed = False
                else:
                    if response.status_code != 200:
                        self.log_test(test_case["name"], True, 
                                    f"Correctly rejected with HTTP {response.status_code}")
                    else:
                        self.log_test(test_case["name"], False, 
                                    "Expected failure but request succeeded")
                        all_passed = False
                        
            except Exception as e:
                if test_case["should_succeed"]:
                    self.log_test(test_case["name"], False, f"Exception: {str(e)}")
                    all_passed = False
                else:
                    self.log_test(test_case["name"], True, f"Correctly failed with exception")
        
        return all_passed
    
    def run_all_tests(self):
        """Run all backend tests"""
        print("=" * 60)
        print("TRAVEL DESTINATION RECOMMENDATION SYSTEM - BACKEND TESTS")
        print("=" * 60)
        print(f"Testing backend at: {self.base_url}")
        print()
        
        # Test basic endpoints
        print("🔍 BASIC ENDPOINT TESTS")
        print("-" * 30)
        health_ok = self.test_health_check()
        destinations = self.test_get_destinations()
        popular_queries = self.test_popular_queries()
        
        print()
        
        # Test recommendation engine
        print("🤖 NLP RECOMMENDATION ENGINE TESTS")
        print("-" * 40)
        recommendations_ok = self.test_recommendation_engine()
        
        print()
        
        # Test filters
        print("🔧 FILTER FUNCTIONALITY TESTS")
        print("-" * 35)
        filters_ok = self.test_recommendation_filters()
        
        print()
        
        # Test edge cases
        print("⚠️  EDGE CASE TESTS")
        print("-" * 25)
        edge_cases_ok = self.test_edge_cases()
        
        print()
        
        # Summary
        print("=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        
        total_tests = len(self.test_results)
        passed_tests = sum(1 for result in self.test_results if result["success"])
        failed_tests = total_tests - passed_tests
        
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {passed_tests}")
        print(f"Failed: {failed_tests}")
        print(f"Success Rate: {(passed_tests/total_tests)*100:.1f}%")
        
        if failed_tests > 0:
            print("\n❌ FAILED TESTS:")
            for result in self.test_results:
                if not result["success"]:
                    print(f"  - {result['test']}: {result['details']}")
        
        print()
        
        # Overall assessment
        critical_components = [health_ok, destinations is not None, recommendations_ok]
        if all(critical_components):
            print("✅ OVERALL STATUS: BACKEND IS WORKING")
            return True
        else:
            print("❌ OVERALL STATUS: CRITICAL ISSUES FOUND")
            return False

if __name__ == "__main__":
    tester = TravelAPITester()
    success = tester.run_all_tests()
    exit(0 if success else 1)