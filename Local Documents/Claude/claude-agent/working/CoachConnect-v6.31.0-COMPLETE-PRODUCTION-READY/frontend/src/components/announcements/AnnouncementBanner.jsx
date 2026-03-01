/**
 * AnnouncementBanner Component - CoachConnect v5.7.0
 * Display in-app announcements at top of app
 */

import React, { useState, useEffect } from 'react';
import { IoClose, IoInformationCircle, IoWarning, IoCheckmarkCircle, IoMegaphoneOutline } from 'react-icons/io5';
import api from '../../services/api';

const AnnouncementBanner = () => {
  const [announcements, setAnnouncements] = useState([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [dismissed, setDismissed] = useState([]);

  useEffect(() => {
    loadAnnouncements();
    loadDismissedAnnouncements();
  }, []);

  const loadAnnouncements = async () => {
    try {
      const response = await api.get('/announcements/active');
      setAnnouncements(response.data.announcements || []);
    } catch (error) {
      console.error('Error loading announcements:', error);
    }
  };

  const loadDismissedAnnouncements = () => {
    const dismissedIds = JSON.parse(localStorage.getItem('dismissed_announcements') || '[]');
    setDismissed(dismissedIds);
  };

  const handleDismiss = (announcementId) => {
    // Add to dismissed list
    const newDismissed = [...dismissed, announcementId];
    setDismissed(newDismissed);
    localStorage.setItem('dismissed_announcements', JSON.stringify(newDismissed));

    // Track dismissal
    api.post(`/announcements/${announcementId}/dismiss`).catch(err => {
      console.error('Error tracking dismissal:', err);
    });

    // Show next announcement if available
    if (currentIndex < announcements.length - 1) {
      setCurrentIndex(currentIndex + 1);
    }
  };

  const handleClick = (announcementId, actionUrl) => {
    // Track click
    api.post(`/announcements/${announcementId}/click`).catch(err => {
      console.error('Error tracking click:', err);
    });

    // Navigate
    if (actionUrl) {
      if (actionUrl.startsWith('http')) {
        window.open(actionUrl, '_blank');
      } else {
        window.location.href = actionUrl;
      }
    }
  };

  // Filter out dismissed announcements
  const visibleAnnouncements = announcements.filter(a => !dismissed.includes(a.id));

  if (visibleAnnouncements.length === 0) {
    return null;
  }

  const currentAnnouncement = visibleAnnouncements[currentIndex];

  if (!currentAnnouncement) {
    return null;
  }

  const getIcon = (type) => {
    const icons = {
      info: <IoInformationCircle className="w-5 h-5 flex-shrink-0" />,
      warning: <IoWarning className="w-5 h-5 flex-shrink-0" />,
      success: <IoCheckmarkCircle className="w-5 h-5 flex-shrink-0" />,
      promo: <IoMegaphoneOutline className="w-5 h-5 flex-shrink-0" />
    };

    return icons[type] || icons.info;
  };

  const getStyles = (type) => {
    const styles = {
      info: 'bg-blue-600 text-white',
      warning: 'bg-yellow-500 text-gray-900',
      success: 'bg-green-600 text-white',
      promo: 'bg-gradient-to-r from-purple-600 to-indigo-600 text-white'
    };

    return styles[type] || styles.info;
  };

  return (
    <div className={`w-full ${getStyles(currentAnnouncement.type)} shadow-lg`}>
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 flex-1 min-w-0">
            {getIcon(currentAnnouncement.type)}
            
            <div className="flex-1 min-w-0">
              <p className="font-semibold text-sm sm:text-base">
                {currentAnnouncement.title}
              </p>
              {currentAnnouncement.message && (
                <p className="text-sm opacity-90 truncate">
                  {currentAnnouncement.message}
                </p>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 flex-shrink-0">
            {currentAnnouncement.action_url && currentAnnouncement.action_text && (
              <button
                onClick={() => handleClick(currentAnnouncement.id, currentAnnouncement.action_url)}
                className="px-4 py-1.5 bg-white bg-opacity-20 hover:bg-opacity-30 rounded-lg text-sm font-semibold transition-colors whitespace-nowrap"
              >
                {currentAnnouncement.action_text}
              </button>
            )}
            
            {currentAnnouncement.dismissible !== false && (
              <button
                onClick={() => handleDismiss(currentAnnouncement.id)}
                className="p-1.5 hover:bg-white hover:bg-opacity-20 rounded transition-colors"
                aria-label="Dismiss"
              >
                <IoClose className="w-5 h-5" />
              </button>
            )}
          </div>
        </div>

        {/* Multiple announcements indicator */}
        {visibleAnnouncements.length > 1 && (
          <div className="flex items-center justify-center gap-1 mt-2">
            {visibleAnnouncements.map((_, index) => (
              <button
                key={index}
                onClick={() => setCurrentIndex(index)}
                className={`w-2 h-2 rounded-full transition-all ${
                  index === currentIndex 
                    ? 'bg-white w-4' 
                    : 'bg-white bg-opacity-50'
                }`}
                aria-label={`Go to announcement ${index + 1}`}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default AnnouncementBanner;
