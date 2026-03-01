/**
 * ProfilePage Component - CoachConnect v5.0.5
 * User profile view with listings, reviews, and stats
 */

import React, { useState, useEffect, useCallback } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { 
  User,
  MapPin,
  Mail,
  Phone,
  Calendar,
  Award,
  Star,
  MessageCircle,
  Edit,
  Briefcase,
  Globe,
  Clock,
  CheckCircle,
  Loader,
  AlertCircle,
  Settings as SettingsIcon,
  FileText,
  TrendingUp
} from 'lucide-react';
import { userAPI, reviewAPI, listingAPI } from '../services/api';
import { useAuth } from '../contexts/AuthContext';

const ProfilePage = () => {
  const { userId } = useParams();
  const navigate = useNavigate();
  const { user: currentUser } = useAuth();
  
  const [profile, setProfile] = useState(null);
  const [reviews, setReviews] = useState([]);
  const [listings, setListings] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('about'); // about, listings, reviews
  
  const isOwnProfile = !userId || userId === currentUser?.id?.toString();

  // Load profile data
  const loadProfile = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      
      let profileData;
      if (isOwnProfile) {
        const response = await userAPI.getProfile();
        profileData = response.data;
      } else {
        const response = await userAPI.getUser(userId);
        profileData = response.data;
      }
      
      setProfile(profileData);
      
      // Load reviews
      const reviewsResponse = await reviewAPI.getReviews(profileData.id);
      setReviews(reviewsResponse.data.reviews || []);
      
      // Load listings if provider
      if (profileData.is_provider || profileData.role === 'provider') {
        const listingsResponse = await listingAPI.getListings({ 
          user_id: profileData.id,
          status: 'active' 
        });
        setListings(listingsResponse.data.listings || []);
      }
    } catch (err) {
      setError(err.response?.data?.message || 'Failed to load profile');
    } finally {
      setLoading(false);
    }
  }, [userId, isOwnProfile]);

  useEffect(() => {
    loadProfile();
  }, [loadProfile]);

  // Calculate average rating
  const averageRating = reviews.length > 0
    ? (reviews.reduce((sum, r) => sum + r.rating, 0) / reviews.length).toFixed(1)
    : 0;

  // Format date
  const formatDate = (dateString) => {
    return new Date(dateString).toLocaleDateString([], { 
      month: 'long', 
      year: 'numeric' 
    });
  };

  // Loading state
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <Loader className="w-8 h-8 animate-spin text-indigo-600 mx-auto mb-3" />
          <p className="text-gray-600">Loading profile...</p>
        </div>
      </div>
    );
  }

  // Error state
  if (error || !profile) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-lg shadow-md p-8 max-w-md text-center">
          <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
          <h2 className="text-xl font-bold text-gray-900 mb-2">Oops!</h2>
          <p className="text-gray-600 mb-6">{error || 'Profile not found'}</p>
          <button
            onClick={() => navigate('/')}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors"
          >
            Go Home
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 pb-20">
      {/* Header/Cover */}
      <div className="bg-gradient-to-r from-indigo-600 to-purple-600 h-32" />
      
      {/* Profile Card */}
      <div className="container-custom -mt-16">
        <div className="bg-white rounded-lg shadow-md p-6 mb-6">
          <div className="flex flex-col md:flex-row items-start gap-6">
            {/* Avatar */}
            <div className="relative">
              <img loading=\"lazy\"
                src={profile.avatar_url || '/default-avatar.png'}
                alt={profile.display_name || profile.full_name}
                className="w-32 h-32 rounded-full object-cover border-4 border-white shadow-lg"
              />
              {profile.verified && (
                <div className="absolute bottom-0 right-0 bg-blue-500 text-white p-2 rounded-full border-2 border-white">
                  <CheckCircle className="w-5 h-5" />
                </div>
              )}
            </div>
            
            {/* Info */}
            <div className="flex-1">
              <div className="flex flex-col md:flex-row md:items-start md:justify-between mb-4">
                <div>
                  <h1 className="text-3xl font-bold text-gray-900 mb-2">
                    {profile.display_name || profile.full_name}
                  </h1>
                  
                  {profile.tagline && (
                    <p className="text-lg text-gray-600 mb-3">{profile.tagline}</p>
                  )}
                  
                  <div className="flex flex-wrap gap-3 text-sm text-gray-600">
                    {profile.location && (
                      <div className="flex items-center gap-1">
                        <MapPin className="w-4 h-4" />
                        {profile.location}
                      </div>
                    )}
                    
                    {profile.member_since && (
                      <div className="flex items-center gap-1">
                        <Calendar className="w-4 h-4" />
                        Member since {formatDate(profile.member_since || profile.created_at)}
                      </div>
                    )}
                  </div>
                </div>
                
                {/* Actions */}
                <div className="flex gap-2 mt-4 md:mt-0">
                  {isOwnProfile ? (
                    <>
                      <button
                        onClick={() => navigate('/profile/edit')}
                        className="bg-indigo-600 text-white px-4 py-2 rounded-lg hover:bg-indigo-700 transition-colors flex items-center gap-2"
                      >
                        <Edit className="w-4 h-4" />
                        Edit Profile
                      </button>
                      <button
                        onClick={() => navigate('/settings')}
                        className="bg-gray-200 text-gray-800 px-4 py-2 rounded-lg hover:bg-gray-300 transition-colors"
                      >
                        <SettingsIcon className="w-4 h-4" />
                      </button>
                    </>
                  ) : (
                    <button
                      onClick={() => navigate('/messages')}
                      className="bg-indigo-600 text-white px-4 py-2 rounded-lg hover:bg-indigo-700 transition-colors flex items-center gap-2"
                    >
                      <MessageCircle className="w-4 h-4" />
                      Message
                    </button>
                  )}
                </div>
              </div>
              
              {/* Stats */}
              <div className="grid grid-cols-3 gap-4 pt-4 border-t border-gray-200">
                <div className="text-center">
                  <div className="flex items-center justify-center gap-1 mb-1">
                    <Star className="w-5 h-5 text-yellow-500 fill-current" />
                    <span className="text-2xl font-bold text-gray-900">{averageRating}</span>
                  </div>
                  <p className="text-sm text-gray-600">{reviews.length} Reviews</p>
                </div>
                
                <div className="text-center">
                  <p className="text-2xl font-bold text-gray-900">{listings.length}</p>
                  <p className="text-sm text-gray-600">Listings</p>
                </div>
                
                <div className="text-center">
                  <p className="text-2xl font-bold text-gray-900">
                    {profile.total_sessions || 0}
                  </p>
                  <p className="text-sm text-gray-600">Sessions</p>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Tabs */}
        <div className="bg-white rounded-lg shadow-md mb-6">
          <div className="border-b border-gray-200">
            <div className="flex gap-4 px-6">
              {['about', 'listings', 'reviews'].map((tab) => (
                <button
                  key={tab}
                  onClick={() => setActiveTab(tab)}
                  className={`py-4 px-2 border-b-2 font-medium transition-colors ${
                    activeTab === tab
                      ? 'border-indigo-600 text-indigo-600'
                      : 'border-transparent text-gray-600 hover:text-gray-900'
                  }`}
                >
                  {tab.charAt(0).toUpperCase() + tab.slice(1)}
                </button>
              ))}
            </div>
          </div>
          
          {/* Tab Content */}
          <div className="p-6">
            {/* About Tab */}
            {activeTab === 'about' && (
              <div className="space-y-6">
                {/* Bio */}
                {profile.bio && (
                  <div>
                    <h3 className="text-lg font-semibold text-gray-900 mb-3">About</h3>
                    <p className="text-gray-700 whitespace-pre-wrap">{profile.bio}</p>
                  </div>
                )}
                
                {/* Contact Info */}
                <div>
                  <h3 className="text-lg font-semibold text-gray-900 mb-3">Contact Information</h3>
                  <div className="space-y-2">
                    {profile.email && isOwnProfile && (
                      <div className="flex items-center gap-3 text-gray-700">
                        <Mail className="w-5 h-5 text-gray-400" />
                        {profile.email}
                      </div>
                    )}
                    
                    {profile.phone && (
                      <div className="flex items-center gap-3 text-gray-700">
                        <Phone className="w-5 h-5 text-gray-400" />
                        {profile.phone}
                      </div>
                    )}
                    
                    {profile.website && (
                      <div className="flex items-center gap-3 text-gray-700">
                        <Globe className="w-5 h-5 text-gray-400" />
                        <a 
                          href={profile.website} 
                          target="_blank" 
                          rel="noopener noreferrer"
                          className="text-indigo-600 hover:underline"
                        >
                          {profile.website}
                        </a>
                      </div>
                    )}
                  </div>
                </div>
                
                {/* Expertise */}
                {profile.specialties && profile.specialties.length > 0 && (
                  <div>
                    <h3 className="text-lg font-semibold text-gray-900 mb-3">Specialties</h3>
                    <div className="flex flex-wrap gap-2">
                      {profile.specialties.map((specialty, index) => (
                        <span 
                          key={index}
                          className="bg-indigo-100 text-indigo-700 px-3 py-1 rounded-full text-sm"
                        >
                          {specialty}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                
                {/* Certifications */}
                {profile.certifications && profile.certifications.length > 0 && (
                  <div>
                    <h3 className="text-lg font-semibold text-gray-900 mb-3">Certifications</h3>
                    <div className="space-y-2">
                      {profile.certifications.map((cert, index) => (
                        <div key={index} className="flex items-start gap-3">
                          <Award className="w-5 h-5 text-indigo-600 mt-0.5" />
                          <span className="text-gray-700">{cert}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                
                {/* Experience */}
                {profile.years_experience && (
                  <div>
                    <h3 className="text-lg font-semibold text-gray-900 mb-3">Experience</h3>
                    <div className="flex items-center gap-3 text-gray-700">
                      <Briefcase className="w-5 h-5 text-gray-400" />
                      {profile.years_experience}+ years of coaching experience
                    </div>
                  </div>
                )}
              </div>
            )}
            
            {/* Listings Tab */}
            {activeTab === 'listings' && (
              <div>
                {listings.length === 0 ? (
                  <div className="text-center py-12">
                    <FileText className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                    <p className="text-gray-600">No active listings</p>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {listings.map((listing) => (
                      <div
                        key={listing.id}
                        onClick={() => navigate(`/listings/${listing.id}`)}
                        className="bg-gray-50 rounded-lg p-4 hover:shadow-md transition-shadow cursor-pointer border border-gray-200"
                      >
                        <h4 className="font-semibold text-gray-900 mb-2">{listing.title}</h4>
                        <p className="text-sm text-gray-600 mb-3 line-clamp-2">
                          {listing.description}
                        </p>
                        <div className="flex items-center justify-between">
                          <span className="text-lg font-bold text-indigo-600">
                            ${listing.hourly_rate}/hr
                          </span>
                          <span className="text-sm text-gray-500">
                            {listing.session_duration} min
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
            
            {/* Reviews Tab */}
            {activeTab === 'reviews' && (
              <div>
                {reviews.length === 0 ? (
                  <div className="text-center py-12">
                    <Star className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                    <p className="text-gray-600">No reviews yet</p>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {reviews.map((review) => (
                      <div key={review.id} className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                        <div className="flex items-start justify-between mb-3">
                          <div className="flex items-center gap-3">
                            <img loading=\"lazy\"
                              src={review.reviewer_avatar || '/default-avatar.png'}
                              alt={review.reviewer_name}
                              className="w-10 h-10 rounded-full object-cover"
                            />
                            <div>
                              <p className="font-semibold text-gray-900">{review.reviewer_name}</p>
                              <div className="flex items-center gap-1">
                                {[1, 2, 3, 4, 5].map((star) => (
                                  <Star
                                    key={star}
                                    className={`w-4 h-4 ${
                                      star <= review.rating
                                        ? 'text-yellow-500 fill-current'
                                        : 'text-gray-300'
                                    }`}
                                  />
                                ))}
                              </div>
                            </div>
                          </div>
                          <span className="text-sm text-gray-500">
                            {formatDate(review.created_at)}
                          </span>
                        </div>
                        
                        {review.comment && (
                          <p className="text-gray-700">{review.comment}</p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default ProfilePage;
