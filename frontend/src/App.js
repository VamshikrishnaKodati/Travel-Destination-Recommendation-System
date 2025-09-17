import React, { useState, useEffect } from 'react';
import './App.css';

const API_BASE_URL = process.env.REACT_APP_BACKEND_URL;

function App() {
  const [query, setQuery] = useState('');
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [allDestinations, setAllDestinations] = useState([]);
  const [popularQueries, setPopularQueries] = useState([]);
  const [budgetPlanner, setBudgetPlanner] = useState(null);
  const [showBudgetPlanner, setShowBudgetPlanner] = useState(false);
  const [filters, setFilters] = useState({
    budget: '',
    climate: '',
    activities: [],
    totalBudget: '',
    durationDays: '',
    departureCity: '',
    travelStyle: ''
  });

  // Fetch initial data
  useEffect(() => {
    fetchAllDestinations();
    fetchPopularQueries();
  }, []);

  const fetchAllDestinations = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/destinations`);
      const data = await response.json();
      setAllDestinations(data);
    } catch (error) {
      console.error('Error fetching destinations:', error);
    }
  };

  const fetchPopularQueries = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/popular-queries`);
      const data = await response.json();
      setPopularQueries(data.popular_queries || []);
    } catch (error) {
      console.error('Error fetching popular queries:', error);
    }
  };

  const handleSearch = async () => {
    if (!query.trim()) return;
    
    setLoading(true);
    try {
      const searchData = {
        query: query.trim(),
        budget_filter: filters.budget || null,
        climate_filter: filters.climate || null,
        activity_filter: filters.activities.length > 0 ? filters.activities : null,
        max_results: 8,
        total_budget: filters.totalBudget ? parseInt(filters.totalBudget) : null,
        duration_days: filters.durationDays ? parseInt(filters.durationDays) : null,
        departure_city: filters.departureCity || null,
        travel_style: filters.travelStyle || null
      };

      console.log('Sending enhanced search request:', searchData);

      const response = await fetch(`${API_BASE_URL}/api/recommendations`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(searchData)
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      console.log('Received enhanced recommendations:', data);
      
      setRecommendations(data);
      
      if (data.length === 0) {
        alert('No destinations found matching your criteria. Try a different search or adjust filters.');
      }
    } catch (error) {
      console.error('Error getting recommendations:', error);
      alert(`Error getting recommendations: ${error.message}. Please try again.`);
      setRecommendations([]);
    } finally {
      setLoading(false);
    }
  };

  const fetchBudgetPlanner = async (destinationName) => {
    try {
      const days = filters.durationDays || 3;
      const budget = filters.totalBudget || 15000;
      
      const response = await fetch(`${API_BASE_URL}/api/budget-planner/${destinationName}?days=${days}&budget=${budget}`);
      const data = await response.json();
      setBudgetPlanner(data);
      setShowBudgetPlanner(true);
    } catch (error) {
      console.error('Error fetching budget planner:', error);
    }
  };

  const handleFilterChange = (filterType, value) => {
    setFilters(prev => ({
      ...prev,
      [filterType]: value
    }));
  };

  const handleActivityToggle = (activity) => {
    setFilters(prev => ({
      ...prev,
      activities: prev.activities.includes(activity)
        ? prev.activities.filter(a => a !== activity)
        : [...prev.activities, activity]
    }));
  };

  const handlePopularQueryClick = (popularQuery) => {
    setQuery(popularQuery);
  };

  const EnhancedDestinationCard = ({ recommendation }) => {
    const { destination, similarity_score, match_reasons, budget_breakdown, ai_insights } = recommendation;
    
    return (
      <div className="enhanced-destination-card">
        <div className="destination-image">
          <img src={destination.image_url} alt={destination.name} />
          <div className="destination-rating">
            <span className="rating-stars">★</span>
            <span>{destination.rating}</span>
          </div>
          <div className="destination-cost">
            ₹{destination.avg_cost_per_day}/day
          </div>
        </div>
        
        <div className="destination-content">
          <div className="destination-header">
            <h3 className="destination-name">{destination.name}</h3>
            <span className="destination-country">{destination.country}</span>
          </div>
          
          <p className="destination-description">
            {destination.description.substring(0, 120)}...
          </p>
          
          <div className="destination-details">
            <div className="detail-item">
              <span className="detail-label">Climate:</span>
              <span className="detail-value climate-tag">{destination.climate}</span>
            </div>
            
            <div className="detail-item">
              <span className="detail-label">Budget:</span>
              <span className={`detail-value budget-tag budget-${destination.budget_range}`}>
                {destination.budget_range}
              </span>
            </div>
            
            <div className="detail-item">
              <span className="detail-label">Best Time:</span>
              <span className="detail-value">{destination.best_time_to_visit}</span>
            </div>
          </div>
          
          <div className="destination-activities">
            {destination.activities.slice(0, 4).map((activity, idx) => (
              <span key={idx} className="activity-tag">{activity}</span>
            ))}
            {destination.activities.length > 4 && (
              <span className="activity-tag more">+{destination.activities.length - 4} more</span>
            )}
          </div>

          {/* Enhanced Features */}
          {destination.nearby_attractions && destination.nearby_attractions.length > 0 && (
            <div className="nearby-attractions">
              <h5>🎯 Top Attractions:</h5>
              <div className="attractions-list">
                {destination.nearby_attractions.slice(0, 3).map((attraction, idx) => (
                  <span key={idx} className="attraction-tag">{attraction}</span>
                ))}
              </div>
            </div>
          )}

          {destination.local_cuisine && destination.local_cuisine.length > 0 && (
            <div className="local-cuisine">
              <h5>🍽️ Must Try:</h5>
              <div className="cuisine-list">
                {destination.local_cuisine.slice(0, 3).map((dish, idx) => (
                  <span key={idx} className="cuisine-tag">{dish}</span>
                ))}
              </div>
            </div>
          )}

          {/* Transport Options */}
          {destination.transport_options && destination.transport_options.length > 0 && (
            <div className="transport-options">
              <h5>🚌 Transport Options:</h5>
              {destination.transport_options.slice(0, 2).map((transport, idx) => (
                <div key={idx} className="transport-item">
                  <span className="transport-mode">{transport.mode} - ₹{transport.price}</span>
                  <span className="transport-duration">({transport.duration})</span>
                </div>
              ))}
            </div>
          )}

          {/* Hotel Options */}
          {destination.hotel_options && destination.hotel_options.length > 0 && (
            <div className="hotel-options">
              <h5>🏨 Stay Options:</h5>
              {destination.hotel_options.slice(0, 2).map((hotel, idx) => (
                <div key={idx} className="hotel-item">
                  <span className="hotel-name">{hotel.name}</span>
                  <span className="hotel-price">₹{hotel.price_per_night}/night</span>
                  <span className="hotel-rating">★{hotel.rating}</span>
                </div>
              ))}
            </div>
          )}

          {/* Budget Breakdown */}
          {budget_breakdown && (
            <div className="budget-breakdown">
              <h5>💰 Budget Breakdown:</h5>
              <div className="budget-items">
                <div className="budget-item">
                  <span>Transport: ₹{budget_breakdown.transport}</span>
                </div>
                <div className="budget-item">
                  <span>Stay: ₹{budget_breakdown.accommodation}</span>
                </div>
                <div className="budget-item">
                  <span>Food: ₹{budget_breakdown.food}</span>
                </div>
                <div className="budget-item">
                  <span>Activities: ₹{budget_breakdown.activities}</span>
                </div>
              </div>
            </div>
          )}

          {/* AI Insights */}
          {ai_insights && (
            <div className="ai-insights">
              <h5>🤖 AI Travel Tips:</h5>
              <p className="ai-text">{ai_insights}</p>
            </div>
          )}
          
          {match_reasons && match_reasons.length > 0 && (
            <div className="match-reasons">
              <h4>Why this matches:</h4>
              <ul>
                {match_reasons.map((reason, idx) => (
                  <li key={idx}>{reason}</li>
                ))}
              </ul>
            </div>
          )}
          
          <div className="card-actions">
            <div className="similarity-score">
              <span>Match Score: {Math.round(similarity_score * 100)}%</span>
            </div>
            <button 
              className="budget-planner-btn"
              onClick={() => fetchBudgetPlanner(destination.name)}
            >
              📊 Plan Budget
            </button>
          </div>
        </div>
      </div>
    );
  };

  const BudgetPlannerModal = () => {
    if (!showBudgetPlanner || !budgetPlanner) return null;

    return (
      <div className="modal-overlay">
        <div className="budget-modal">
          <div className="modal-header">
            <h3>💰 Budget Planner - {budgetPlanner.destination}</h3>
            <button onClick={() => setShowBudgetPlanner(false)}>✕</button>
          </div>
          <div className="modal-content">
            <div className="budget-summary">
              <h4>Trip Summary</h4>
              <p>Duration: {budgetPlanner.duration_days} days</p>
              <p>Total Budget: ₹{budgetPlanner.total_budget}</p>
              <p>Daily Average: ₹{budgetPlanner.breakdown.daily_average}</p>
            </div>
            
            <div className="budget-breakdown-detail">
              <h4>Cost Breakdown</h4>
              <div className="breakdown-item">
                <span>🚌 Transport</span>
                <span>₹{budgetPlanner.breakdown.transport}</span>
              </div>
              <div className="breakdown-item">
                <span>🏨 Accommodation</span>
                <span>₹{budgetPlanner.breakdown.accommodation}</span>
              </div>
              <div className="breakdown-item">
                <span>🍽️ Food</span>
                <span>₹{budgetPlanner.breakdown.food}</span>
              </div>
              <div className="breakdown-item">
                <span>🎯 Activities</span>
                <span>₹{budgetPlanner.breakdown.activities}</span>
              </div>
            </div>

            <div className="cost-saving-tips">
              <h4>💡 Cost Saving Tips</h4>
              <ul>
                {budgetPlanner.cost_saving_tips.map((tip, idx) => (
                  <li key={idx}>{tip}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="App">
      {/* Hero Section */}
      <div className="hero-section">
        <div className="hero-content">
          <h1 className="hero-title">
            🌍 Enhanced Travel Destination Planner
          </h1>
          <p className="hero-subtitle">
            AI-powered recommendations with budget planning, transport options & personalized insights
          </p>
          
          {/* Search Section */}
          <div className="search-section">
            <div className="search-container">
              <input
                type="text"
                className="search-input"
                placeholder="Describe your dream vacation... (e.g., 'Delhi historical places under 20000')"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyPress={(e) => e.key === 'Enter' && handleSearch()}
              />
              <button 
                className="search-button"
                onClick={handleSearch}
                disabled={loading || !query.trim()}
              >
                {loading ? '🔍 Searching...' : '🔍 Find Destinations'}
              </button>
            </div>
          </div>

          {/* Popular Queries */}
          {popularQueries.length > 0 && recommendations.length === 0 && (
            <div className="popular-queries">
              <p>Popular searches:</p>
              <div className="query-tags">
                {popularQueries.slice(0, 4).map((popularQuery, idx) => (
                  <button
                    key={idx}
                    className="query-tag"
                    onClick={() => handlePopularQueryClick(popularQuery)}
                  >
                    {popularQuery}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Enhanced Filters Section */}
      <div className="filters-section">
        <div className="filters-container">
          <h3>🎯 Personalize Your Trip</h3>
          
          <div className="filters-grid">
            {/* Basic Filters */}
            <div className="filter-group">
              <label>Budget Range:</label>
              <select 
                value={filters.budget} 
                onChange={(e) => handleFilterChange('budget', e.target.value)}
              >
                <option value="">Any Budget</option>
                <option value="low">Budget-Friendly</option>
                <option value="medium">Mid-Range</option>
                <option value="high">Luxury</option>
              </select>
            </div>

            <div className="filter-group">
              <label>Preferred Climate:</label>
              <select 
                value={filters.climate} 
                onChange={(e) => handleFilterChange('climate', e.target.value)}
              >
                <option value="">Any Climate</option>
                <option value="tropical">Tropical</option>
                <option value="continental">Continental (Delhi, Agra)</option>
                <option value="temperate">Temperate</option>
                <option value="desert">Desert (Rajasthan, Dubai)</option>
                <option value="mountain">Mountain</option>
              </select>
            </div>

            {/* Enhanced Planning Filters */}
            <div className="filter-group">
              <label>Total Budget (₹):</label>
              <input
                type="number"
                placeholder="e.g., 25000"
                value={filters.totalBudget}
                onChange={(e) => handleFilterChange('totalBudget', e.target.value)}
              />
            </div>

            <div className="filter-group">
              <label>Trip Duration (days):</label>
              <input
                type="number"
                placeholder="e.g., 3"
                value={filters.durationDays}
                onChange={(e) => handleFilterChange('durationDays', e.target.value)}
              />
            </div>

            <div className="filter-group">
              <label>Departure City:</label>
              <input
                type="text"
                placeholder="e.g., Mumbai, Delhi"
                value={filters.departureCity}
                onChange={(e) => handleFilterChange('departureCity', e.target.value)}
              />
            </div>

            <div className="filter-group">
              <label>Travel Style:</label>
              <select 
                value={filters.travelStyle} 
                onChange={(e) => handleFilterChange('travelStyle', e.target.value)}
              >
                <option value="">Any Style</option>
                <option value="budget">Budget Backpacker</option>
                <option value="luxury">Luxury Travel</option>
                <option value="adventure">Adventure Seeker</option>
                <option value="cultural">Cultural Explorer</option>
                <option value="romantic">Romantic Getaway</option>
              </select>
            </div>

            {/* Activity Filters */}
            <div className="filter-group activities-filter">
              <label>Preferred Activities:</label>
              <div className="activity-checkboxes">
                {['historical tours', 'cultural tours', 'food experiences', 'beach relaxation', 'shopping', 'photography', 'heritage walks', 'nightlife', 'water sports', 'palace visits', 'spa treatments', 'adventure sports'].map((activity) => (
                  <label key={activity} className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={filters.activities.includes(activity)}
                      onChange={() => handleActivityToggle(activity)}
                    />
                    <span>{activity}</span>
                  </label>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Results Section */}
      {recommendations.length > 0 && (
        <div className="results-section">
          <div className="results-header">
            <h2>🎯 Perfect Matches for You</h2>
            <p>Found {recommendations.length} destinations with budget planning & AI insights</p>
          </div>
          
          <div className="destinations-grid">
            {recommendations.map((recommendation, idx) => (
              <EnhancedDestinationCard key={idx} recommendation={recommendation} />
            ))}
          </div>
        </div>
      )}

      {/* All Destinations Section */}
      {recommendations.length === 0 && !loading && allDestinations.length > 0 && (
        <div className="all-destinations-section">
          <div className="section-header">
            <h2>🏖️ Explore Popular Destinations</h2>
            <p>Browse our curated collection with enhanced planning features</p>
          </div>
          
          <div className="destinations-grid">
            {allDestinations.slice(0, 6).map((destination, idx) => (
              <EnhancedDestinationCard 
                key={idx} 
                recommendation={{
                  destination: destination,
                  similarity_score: 0,
                  match_reasons: []
                }} 
              />
            ))}
          </div>
        </div>
      )}

      {/* Loading State */}
      {loading && (
        <div className="loading-section">
          <div className="loading-spinner"></div>
          <p>Finding your perfect destinations with AI insights...</p>
        </div>
      )}

      {/* Budget Planner Modal */}
      <BudgetPlannerModal />

      {/* Footer */}
      <footer className="app-footer">
        <div className="footer-content">
          <p>🌟 Enhanced Travel Destination Recommendation System</p>
          <p>Powered by AI • Budget Planning • Transport Options • Hotel Recommendations</p>
        </div>
      </footer>
    </div>
  );
}

export default App;