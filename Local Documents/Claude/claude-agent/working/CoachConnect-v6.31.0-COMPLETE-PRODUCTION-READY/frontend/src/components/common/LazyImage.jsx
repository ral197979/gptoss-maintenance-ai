/**
 * LazyImage Component - CoachConnect v5.4.0
 * Lazy loads images using Intersection Observer for better performance
 */

import React, { useState, useEffect, useRef } from 'react';

const LazyImage = ({ 
  src, 
  alt, 
  placeholder = '/placeholder.png',
  className = '',
  onLoad = null,
  threshold = 0.1,
  rootMargin = '50px',
  ...props 
}) => {
  const [imageSrc, setImageSrc] = useState(placeholder);
  const [isLoaded, setIsLoaded] = useState(false);
  const [isInView, setIsInView] = useState(false);
  const imgRef = useRef(null);

  useEffect(() => {
    // If no Intersection Observer support, load immediately
    if (!('IntersectionObserver' in window)) {
      setImageSrc(src);
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            setIsInView(true);
            observer.disconnect();
          }
        });
      },
      {
        threshold,
        rootMargin
      }
    );

    if (imgRef.current) {
      observer.observe(imgRef.current);
    }

    return () => {
      if (imgRef.current) {
        observer.unobserve(imgRef.current);
      }
    };
  }, [threshold, rootMargin]);

  useEffect(() => {
    if (isInView && src !== imageSrc) {
      const img = new Image();
      img.src = src;
      
      img.onload = () => {
        setImageSrc(src);
        setIsLoaded(true);
        if (onLoad) {
          onLoad();
        }
      };

      img.onerror = () => {
        console.error(`Failed to load image: ${src}`);
        setIsLoaded(true);
      };
    }
  }, [isInView, src, imageSrc, onLoad]);

  return (
    <img loading=\"lazy\"
      ref={imgRef}
      src={imageSrc}
      alt={alt}
      className={`${className} ${isLoaded ? 'opacity-100' : 'opacity-70'} transition-opacity duration-300`}
      {...props}
    />
  );
};

export default LazyImage;
