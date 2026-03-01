/**
 * ListingDetailPage Component - CoachConnect v5.0.1
 * Comprehensive listing detail view with reviews, booking, gallery, and share
 */

import React, { useEffect, useState } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import { toast } from 'react-toastify';
import { 
  Star, MapPin, Calendar, DollarSign, Globe, Award, 
  Heart, Share2, Flag, ChevronLeft, Clock, Video, 
  Users, MessageCircle, CheckCircle, X
} from 'lucide-react';
import { listingAPI, reviewAPI } from '../services/api';
import favoritesAPI from '../services/favoritesAPI';
import reportsAPI from '../services/reportsAPI';
import { useAuth } from '../contexts/AuthContext';
import { Share } from '@capacitor/share';
import ReportModal from '../components/modals/ReportModal';

const ListingDetailPage = () => {
  const { id } = useParams();
  const navigate = useNavigate();
  const { user } = useAuth();
  
  const [listing, setListing] = useState(null);
  const [reviews, setReviews] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [reviewPage, setReviewPage] = useState(1);
  const [totalReviews, setTotalReviews] = useState(0);
  const [isFavorited, setIsFavorited] = useState(false);
  const [showImageModal, setShowImageModal] = useState(false);
  const [currentImageIndex, setCurrentImageIndex] = useState(0);
  const [showReportModal, setShowReportModal] = useState(false);
  const [favoritesLoading, setFavoritesLoading] = useState(false);

  useEffect(() => {
    loadListingData();
  }, [id]);

  const loadListingData = async () => {
    setLoading(true);
    setError(null);
    
    try {
      // Fetch listing details
      const listingRes = await listingAPI.getListing(id);
      setListing(listingRes.data);
      
      // Fetch reviews
      if (listingRes.data.provider_id) {
        const reviewsRes = await reviewAPI.getReviews(listingRes.data.provider_id, { 
          page: reviewPage, 
          limit: 10 
        });
        setReviews(reviewsRes.data.reviews || []);
        setTotalReviews(reviewsRes.data.total || 0);
      }
      
      // Check if favorited (only if user is logged in)
      if (user) {
        try {
          const favoriteStatus = await favoritesAPI.checkFavorite(id);
          setIsFavorited(favoriteStatus.is_favorited);
        } catch (err) {
          // Not logged in or error checking - ignore
          console.error('Error checking favorite status:', err);
        }
      }
      
      setLoading(false);
    } catch (err) {
      console.error('Error loading listing:', err);
      setError(err.response?.data?.message || 'Failed to load listing');
      setLoading(false);
    }
  };

  const handleShare = async () => {
    try {
      await Share.share({
        title: listing.title,
        text: `Check out this coaching listing: ${listing.title}`,
        url: window.location.href,
        dialogTitle: 'Share Listing'
      });
    } catch (err) {
      console.error('Error sharing:', err);
    }
  };

  const handleFavorite = async () => {
    if (!user) {
      navigate('/login');
      return;
    }
    
    setFavoritesLoading(true);
    
    try {
      await favoritesAPI.toggleFavorite(id, isFavorited);
      setIsFavorited(!isFavorited);
      
      // Show success message
      const message = isFavorited ? 'Removed from favorites' : 'Added to favorites';
      toast.success(message);
    } catch (err) {
      console.error('Error toggling favorite:', err);
      toast.error('Failed to update favorites. Please try again.');
    } finally {
      setFavoritesLoading(false);
    }
  };

  const handleReport = () => {
    if (!user) {
      navigate('/login');
      return;
    }
    setShowReportModal(true);
  };

  const handleBooking = () => {
    // Navigate to booking flow (route implemented in App.jsx)
    navigate(`/bookings/new?listing=${id}`);
  };

  const handleContactCoach = () => {
    if (!user) {
      navigate('/login');
      return;
    }
    // Navigate to messages with coach (messages page handles user param)
    navigate(`/messages?user=${listing.provider_id}`);
  };

  if (loading) {
    return (
      <div className="container-custom py-8">
        <LoadingSkeleton />
      </div>
    );
  }

  if (error) {
    return (
      <div className="container-custom py-8">
        <ErrorState error={error} onRetry={loadListingData} />
      </div>
    );
  }

  if (!listing) {
    return (
      <div className="container-custom py-8">
        <ErrorState error="Listing not found" />
      </div>
    );
  }

  const images = listing.images || [listing.image_url || '/default-listing.png'];
  const avgRating = listing.average_rating || 0;
  const reviewCount = listing.total_reviews || 0;

  return (
    <div className="bg-gray-50 min-h-screen pb-20">
      {/* Back Button */}
      <div className="bg-white border-b sticky top-0 z-10">
        <div className="container-custom py-3 flex items-center justify-between">
          <button 
            onClick={() => navigate(-1)}
            className="flex items-center text-gray-700 hover:text-gray-900"
          >
            <ChevronLeft className="w-5 h-5" />
            <span className="ml-1">Back</span>
          </button>
          
          <div className="flex items-center gap-3">
            <button 
              onClick={handleFavorite}
              className="p-2 rounded-full hover:bg-gray-100"
            >
              <Heart 
                className={`w-5 h-5 ${isFavorited ? 'fill-red-500 text-red-500' : 'text-gray-600'}`} 
              />
            </button>
            <button 
              onClick={handleShare}
              className="p-2 rounded-full hover:bg-gray-100"
            >
              <Share2 className="w-5 h-5 text-gray-600" />
            </button>
            <button 
              onClick={handleReport}
              className="p-2 rounded-full hover:bg-gray-100"
            >
              <Flag className="w-5 h-5 text-gray-600" />
            </button>
          </div>
        </div>
      </div>

      {/* Image Gallery */}
      <div className="relative">
        <div 
          className="w-full h-64 bg-gray-200 cursor-pointer"
          onClick={() => setShowImageModal(true)}
        >
          <img loading=\"lazy\" 
            src={images[0]} 
            alt={listing.title}
            className="w-full h-full object-cover"
          />
        </div>
        {images.length > 1 && (
          <div className="absolute bottom-3 right-3 bg-black bg-opacity-60 text-white px-3 py-1 rounded-full text-sm">
            1 / {images.length}
          </div>
        )}
      </div>

      {/* Main Content */}
      <div className="container-custom py-6 space-y-6">
        {/* Title & Category */}
        <div>
          <div className="flex items-start justify-between mb-2">
            <h1 className="text-2xl font-bold text-gray-900 flex-1">
              {listing.title}
            </h1>
          </div>
          
          <div className="flex flex-wrap gap-2 mb-3">
            <span className="px-3 py-1 bg-indigo-100 text-indigo-800 rounded-full text-sm font-medium">
              {listing.category_name || 'Coaching'}
            </span>
            {listing.subcategory_name && (
              <span className="px-3 py-1 bg-purple-100 text-purple-800 rounded-full text-sm">
                {listing.subcategory_name}
              </span>
            )}
          </div>

          {/* Rating */}
          <div className="flex items-center gap-3">
            <div className="flex items-center">
              <Star className="w-5 h-5 text-yellow-400 fill-current" />
              <span className="ml-1 font-semibold text-gray-900">
                {avgRating > 0 ? avgRating.toFixed(1) : 'New'}
              </span>
            </div>
            {reviewCount > 0 && (
              <span className="text-gray-600">
                ({reviewCount} review{reviewCount !== 1 ? 's' : ''})
              </span>
            )}
          </div>
        </div>

        {/* Coach Profile Card */}
        <div className="card">
          <div className="flex items-center gap-4">
            <img loading=\"lazy\" 
              src={listing.provider_avatar || '/default-avatar.png'}
              alt={listing.provider_name}
              className="w-16 h-16 rounded-full object-cover border-2 border-gray-200"
            />
            <div className="flex-1">
              <h3 className="font-semibold text-lg text-gray-900">
                {listing.provider_name}
              </h3>
              <p className="text-gray-600 text-sm">Professional Coach</p>
              {listing.verified && (
                <div className="flex items-center text-green-600 text-sm mt-1">
                  <CheckCircle className="w-4 h-4 mr-1" />
                  Verified
                </div>
              )}
            </div>
            <Link 
              to={`/profile/${listing.provider_id}`}
              className="btn-secondary text-sm"
            >
              View Profile
            </Link>
          </div>
        </div>

        {/* Key Details Grid */}
        <div className="grid grid-cols-2 gap-4">
          <div className="card">
            <div className="flex items-center text-gray-600 mb-2">
              <DollarSign className="w-4 h-4 mr-2" />
              <span className="text-sm font-medium">Price</span>
            </div>
            <p className="text-xl font-bold text-gray-900">
              ${listing.price}/hr
            </p>
          </div>

          <div className="card">
            <div className="flex items-center text-gray-600 mb-2">
              <Clock className="w-4 h-4 mr-2" />
              <span className="text-sm font-medium">Duration</span>
            </div>
            <p className="text-xl font-bold text-gray-900">
              {listing.session_duration || 60} min
            </p>
          </div>

          <div className="card">
            <div className="flex items-center text-gray-600 mb-2">
              {listing.is_online ? <Video className="w-4 h-4 mr-2" /> : <Users className="w-4 h-4 mr-2" />}
              <span className="text-sm font-medium">Format</span>
            </div>
            <p className="text-lg font-semibold text-gray-900">
              {listing.is_online ? 'Online' : 'In-Person'}
            </p>
          </div>

          <div className="card">
            <div className="flex items-center text-gray-600 mb-2">
              <MapPin className="w-4 h-4 mr-2" />
              <span className="text-sm font-medium">Location</span>
            </div>
            <p className="text-sm font-semibold text-gray-900">
              {listing.city || 'Remote'}
            </p>
          </div>
        </div>

        {/* Languages */}
        {listing.languages && listing.languages.length > 0 && (
          <div className="card">
            <div className="flex items-center text-gray-700 mb-3">
              <Globe className="w-5 h-5 mr-2" />
              <h3 className="font-semibold">Languages</h3>
            </div>
            <div className="flex flex-wrap gap-2">
              {listing.languages.map((lang, idx) => (
                <span key={idx} className="px-3 py-1 bg-gray-100 text-gray-700 rounded-full text-sm">
                  {lang}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Certifications */}
        {listing.certifications && listing.certifications.length > 0 && (
          <div className="card">
            <div className="flex items-center text-gray-700 mb-3">
              <Award className="w-5 h-5 mr-2" />
              <h3 className="font-semibold">Certifications</h3>
            </div>
            <div className="space-y-2">
              {listing.certifications.map((cert, idx) => (
                <div key={idx} className="flex items-start">
                  <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                  <span className="text-sm text-gray-700">{cert}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Description */}
        <div className="card">
          <h3 className="font-semibold text-gray-900 mb-3">About This Coaching</h3>
          <div className="prose prose-sm max-w-none text-gray-700">
            {listing.description || 'No description available.'}
          </div>
        </div>

        {/* Availability */}
        {listing.availability && (
          <div className="card">
            <div className="flex items-center text-gray-700 mb-3">
              <Calendar className="w-5 h-5 mr-2" />
              <h3 className="font-semibold">Availability</h3>
            </div>
            <p className="text-gray-600 text-sm">{listing.availability}</p>
          </div>
        )}

        {/* Reviews Section */}
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-semibold text-gray-900">
              Reviews ({totalReviews})
            </h3>
            {avgRating > 0 && (
              <div className="flex items-center">
                <Star className="w-5 h-5 text-yellow-400 fill-current" />
                <span className="ml-1 font-bold text-xl">{avgRating.toFixed(1)}</span>
              </div>
            )}
          </div>

          {reviews.length > 0 ? (
            <div className="space-y-4">
              {reviews.map(review => (
                <ReviewCard key={review.id} review={review} />
              ))}
              
              {reviews.length < totalReviews && (
                <button 
                  onClick={() => setReviewPage(reviewPage + 1)}
                  className="w-full btn-secondary"
                >
                  Load More Reviews
                </button>
              )}
            </div>
          ) : (
            <div className="text-center py-8 text-gray-500">
              <Star className="w-12 h-12 mx-auto mb-3 text-gray-300" />
              <p>No reviews yet</p>
              <p className="text-sm mt-1">Be the first to book and review!</p>
            </div>
          )}
        </div>
      </div>

      {/* Sticky Booking Bar */}
      <div className="fixed bottom-0 left-0 right-0 bg-white border-t shadow-lg z-20">
        <div className="container-custom py-4 flex items-center justify-between">
          <div>
            <p className="text-sm text-gray-600">Starting from</p>
            <p className="text-2xl font-bold text-gray-900">${listing.price}/hr</p>
          </div>
          <div className="flex gap-3">
            <button 
              onClick={handleContactCoach}
              className="btn-secondary flex items-center"
            >
              <MessageCircle className="w-4 h-4 mr-2" />
              Contact
            </button>
            <button 
              onClick={handleBooking}
              className="btn-primary flex items-center"
            >
              <Calendar className="w-4 h-4 mr-2" />
              Book Now
            </button>
          </div>
        </div>
      </div>

      {/* Image Modal */}
      {showImageModal && (
        <ImageModal 
          images={images}
          currentIndex={currentImageIndex}
          onClose={() => setShowImageModal(false)}
          onIndexChange={setCurrentImageIndex}
        />
      )}

      {/* Report Modal */}
      <ReportModal 
        isOpen={showReportModal}
        onClose={() => setShowReportModal(false)}
        listingId={id}
        listingTitle={listing.title}
      />
    </div>
  );
};

// Review Card Component
const ReviewCard = ({ review }) => {
  return (
    <div className="border-b border-gray-200 pb-4 last:border-0">
      <div className="flex items-start gap-3">
        <img loading=\"lazy\" 
          src={review.user_avatar || '/default-avatar.png'}
          alt={review.user_name}
          className="w-10 h-10 rounded-full object-cover"
        />
        <div className="flex-1">
          <div className="flex items-center justify-between mb-1">
            <h4 className="font-semibold text-gray-900">{review.user_name}</h4>
            <span className="text-xs text-gray-500">
              {new Date(review.created_at).toLocaleDateString()}
            </span>
          </div>
          
          <div className="flex items-center mb-2">
            {[1, 2, 3, 4, 5].map(star => (
              <Star 
                key={star}
                className={`w-4 h-4 ${
                  star <= review.rating 
                    ? 'text-yellow-400 fill-current' 
                    : 'text-gray-300'
                }`}
              />
            ))}
          </div>
          
          <p className="text-sm text-gray-700">{review.comment}</p>
        </div>
      </div>
    </div>
  );
};

// Loading Skeleton
const LoadingSkeleton = () => {
  return (
    <div className="space-y-6 animate-pulse">
      <div className="h-8 bg-gray-200 rounded w-3/4"></div>
      <div className="h-64 bg-gray-200 rounded"></div>
      <div className="h-32 bg-gray-200 rounded"></div>
      <div className="grid grid-cols-2 gap-4">
        <div className="h-24 bg-gray-200 rounded"></div>
        <div className="h-24 bg-gray-200 rounded"></div>
      </div>
    </div>
  );
};

// Error State
const ErrorState = ({ error, onRetry }) => {
  return (
    <div className="text-center py-16">
      <div className="w-16 h-16 bg-red-100 rounded-full flex items-center justify-center mx-auto mb-4">
        <X className="w-8 h-8 text-red-600" />
      </div>
      <h2 className="text-xl font-semibold text-gray-900 mb-2">
        {error === 'Listing not found' ? 'Listing Not Found' : 'Oops! Something went wrong'}
      </h2>
      <p className="text-gray-600 mb-6">{error}</p>
      {onRetry && (
        <button onClick={onRetry} className="btn-primary">
          Try Again
        </button>
      )}
      {error === 'Listing not found' && (
        <Link to="/listings" className="block mt-4 text-indigo-600 hover:text-indigo-800">
          Browse All Listings
        </Link>
      )}
    </div>
  );
};

// Image Modal Component
const ImageModal = ({ images, currentIndex, onClose, onIndexChange }) => {
  const handlePrev = () => {
    onIndexChange(currentIndex > 0 ? currentIndex - 1 : images.length - 1);
  };

  const handleNext = () => {
    onIndexChange(currentIndex < images.length - 1 ? currentIndex + 1 : 0);
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-90 z-50 flex items-center justify-center">
      <button 
        onClick={onClose}
        className="absolute top-4 right-4 text-white p-2 hover:bg-white hover:bg-opacity-20 rounded-full"
      >
        <X className="w-6 h-6" />
      </button>
      
      <div className="relative w-full h-full flex items-center justify-center">
        <button 
          onClick={handlePrev}
          className="absolute left-4 text-white p-3 hover:bg-white hover:bg-opacity-20 rounded-full"
        >
          <ChevronLeft className="w-8 h-8" />
        </button>
        
        <img loading=\"lazy\" 
          src={images[currentIndex]}
          alt="Listing"
          className="max-w-full max-h-full object-contain"
        />
        
        <button 
          onClick={handleNext}
          className="absolute right-4 text-white p-3 hover:bg-white hover:bg-opacity-20 rounded-full"
        >
          <ChevronLeft className="w-8 h-8 rotate-180" />
        </button>
        
        <div className="absolute bottom-4 left-1/2 transform -translate-x-1/2 text-white text-sm">
          {currentIndex + 1} / {images.length}
        </div>
      </div>
    </div>
  );
};

export default ListingDetailPage;
