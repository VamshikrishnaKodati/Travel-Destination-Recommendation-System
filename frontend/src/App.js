import React, { useState, useEffect } from 'react';
import './App.css';

const API_BASE_URL = process.env.REACT_APP_BACKEND_URL;

function App() {
  const [query, setQuery] = useState('');
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [allDestinations, setAllDestinations] = useState([]);
  const [popularQueries, setPopularQueries] = useState([]);
  const [filters, setFilters] = useState({
    budget: '',
    climate: '',
    activities: []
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
        max_results: 8
      };

      console.log('Sending search request:', searchData);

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
      console.log('Received recommendations:', data);
      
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

  const DestinationCard = ({ recommendation }) => {
    const { destination, similarity_score, match_reasons } = recommendation;
    
    return (
      <div className="destination-card">
        <div className="destination-image">
          <img src={destination.image_url} alt={destination.name} />
          <div className="destination-rating">
            <span className="rating-stars">★</span>
            <span>{destination.rating}</span>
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
          
          <div className="similarity-score">
            <span>Match Score: {Math.round(similarity_score * 100)}%</span>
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
            🌍 Discover Your Perfect Travel Destination
          </h1>
          <p className="hero-subtitle">
            AI-powered recommendations based on your preferences and dreams
          </p>
          
          {/* Search Section */}
          <div className="search-section">
            <div className="search-container">
              <input
                type="text"
                className="search-input"
                placeholder="Describe your ideal vacation... (e.g., 'peaceful beach with water sports')"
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

      {/* Filters Section */}
      <div className="filters-section">
        <div className="filters-container">
          <h3>Refine Your Search</h3>
          
          <div className="filters-grid">
            {/* Budget Filter */}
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

            {/* Climate Filter */}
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
            <p>Found {recommendations.length} destinations that match your preferences</p>
          </div>
          
          <div className="destinations-grid">
            {recommendations.map((recommendation, idx) => (
              <DestinationCard key={idx} recommendation={recommendation} />
            ))}
          </div>
        </div>
      )}

      {/* All Destinations Section (when no search has been made) */}
      {recommendations.length === 0 && !loading && allDestinations.length > 0 && (
        <div className="all-destinations-section">
          <div className="section-header">
            <h2>🏖️ Explore Popular Destinations</h2>
            <p>Browse our curated collection of amazing travel destinations</p>
          </div>
          
          <div className="destinations-grid">
            {allDestinations.slice(0, 6).map((destination, idx) => (
              <DestinationCard 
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
          <p>Finding your perfect destinations...</p>
        </div>
      )}

      {/* Footer */}
      <footer className="app-footer">
        <div className="footer-content">
          <p>🌟 Travel Destination Recommendation System</p>
          <p>Powered by AI & Machine Learning • Natural Language Processing</p>
        </div>
      </footer>
    </div>
  );
}

export default App;