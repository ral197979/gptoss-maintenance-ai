/**
 * CoachCard Component - CoachConnect v4.0.0
 * Displays coach preview card with key information
 */

import React from 'react';
import { Star, MapPin, Award, Video, Users } from 'lucide-react';

const CoachCard = ({ coach }) => {
  const {
    id,
    display_name,
    avatar_url,
    primary_specialty,
    years_experience,
    average_rating,
    total_reviews,
    city,
    state,
    certifications = [],
    session_formats = [],
    price_range,
    bio,
    featured,
    top_rated
  } = coach;

  const getSpecialtyBadge = (specialty) => {
    const badges = {
      'life_coaching': { label: 'Life Coach', color: 'bg-purple-100 text-purple-800' },
      'business_coaching': { label: 'Business Coach', color: 'bg-blue-100 text-blue-800' },
      'career_coaching': { label: 'Career Coach', color: 'bg-green-100 text-green-800' },
      'executive_coaching': { label: 'Executive Coach', color: 'bg-indigo-100 text-indigo-800' },
      'health_wellness': { label: 'Health & Wellness', color: 'bg-emerald-100 text-emerald-800' },
    };
    return badges[specialty] || { label: specialty, color: 'bg-gray-100 text-gray-800' };
  };

  const badge = getSpecialtyBadge(primary_specialty);

  return (
    <div className="bg-white rounded-lg shadow-md hover:shadow-xl transition-shadow duration-300 overflow-hidden border border-gray-200">
      {/* Header with badges */}
      <div className="relative">
        {featured && (
          <div className="absolute top-2 left-2 bg-yellow-400 text-yellow-900 px-3 py-1 rounded-full text-xs font-semibold flex items-center gap-1">
            <Star className="w-3 h-3 fill-current" />
            Featured
          </div>
        )}
        {top_rated && (
          <div className="absolute top-2 right-2 bg-green-500 text-white px-3 py-1 rounded-full text-xs font-semibold">
            Top Rated
          </div>
        )}
      </div>

      {/* Coach Profile */}
      <div className="p-6">
        <div className="flex items-start gap-4">
          {/* Avatar */}
          <div className="flex-shrink-0">
            <img loading=\"lazy\"
              src={avatar_url || '/default-avatar.png'}
              alt={display_name}
              className="w-20 h-20 rounded-full object-cover border-2 border-gray-200"
            />
          </div>

          {/* Info */}
          <div className="flex-1 min-w-0">
            <h3 className="text-xl font-bold text-gray-900 truncate">
              {display_name}
            </h3>
            
            <div className="mt-1 flex items-center gap-2">
              <span className={`px-2 py-1 rounded-full text-xs font-medium ${badge.color}`}>
                {badge.label}
              </span>
              {certifications.length > 0 && (
                <div className="flex items-center text-xs text-gray-600">
                  <Award className="w-3 h-3 mr-1" />
                  Certified
                </div>
              )}
            </div>

            {/* Rating */}
            <div className="mt-2 flex items-center gap-2">
              <div className="flex items-center">
                <Star className="w-4 h-4 text-yellow-400 fill-current" />
                <span className="ml-1 text-sm font-semibold text-gray-900">
                  {average_rating?.toFixed(1) || 'New'}
                </span>
              </div>
              {total_reviews > 0 && (
                <span className="text-sm text-gray-600">
                  ({total_reviews} review{total_reviews !== 1 ? 's' : ''})
                </span>
              )}
            </div>

            {/* Location */}
            {city && (
              <div className="mt-1 flex items-center text-sm text-gray-600">
                <MapPin className="w-4 h-4 mr-1" />
                {city}, {state}
              </div>
            )}
          </div>
        </div>

        {/* Bio Preview */}
        <p className="mt-4 text-sm text-gray-600 line-clamp-2">
          {bio || 'Experienced coach ready to help you achieve your goals.'}
        </p>

        {/* Key Stats */}
        <div className="mt-4 grid grid-cols-2 gap-4 pt-4 border-t border-gray-200">
          <div>
            <div className="text-xs text-gray-500">Experience</div>
            <div className="text-sm font-semibold text-gray-900">
              {years_experience}+ years
            </div>
          </div>
          <div>
            <div className="text-xs text-gray-500">Price Range</div>
            <div className="text-sm font-semibold text-gray-900">
              {price_range || '$50-150/hr'}
            </div>
          </div>
        </div>

        {/* Session Formats */}
        {session_formats.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-2">
            {session_formats.includes('video_call') && (
              <span className="inline-flex items-center px-2 py-1 bg-blue-50 text-blue-700 text-xs rounded">
                <Video className="w-3 h-3 mr-1" />
                Video
              </span>
            )}
            {session_formats.includes('in_person') && (
              <span className="inline-flex items-center px-2 py-1 bg-green-50 text-green-700 text-xs rounded">
                <Users className="w-3 h-3 mr-1" />
                In-Person
              </span>
            )}
          </div>
        )}

        {/* CTA Button */}
        <button
          onClick={() => window.location.href = `/coach/${id}`}
          className="mt-4 w-full bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-2 px-4 rounded-lg transition-colors duration-200"
        >
          View Profile
        </button>
      </div>
    </div>
  );
};

export default CoachCard;
