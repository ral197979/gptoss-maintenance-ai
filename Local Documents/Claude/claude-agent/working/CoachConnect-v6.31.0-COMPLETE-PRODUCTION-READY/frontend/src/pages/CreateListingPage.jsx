/**
 * CreateListingPage Component - CoachConnect v5.0.2
 * Multi-step form wizard for creating new coaching listings
 */

import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  ChevronLeft, ChevronRight, Check, X, Upload, MapPin, 
  DollarSign, Calendar, Clock, Image as ImageIcon, Award,
  Globe, Video, Users, Plus, Trash2
} from 'lucide-react';
import { listingAPI, fileAPI } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import { Camera } from '@capacitor/camera';
import { CameraResultType, CameraSource } from '@capacitor/camera';

const STEPS = [
  { id: 1, name: 'Basic Info', icon: '📝' },
  { id: 2, name: 'Pricing', icon: '💰' },
  { id: 3, name: 'Availability', icon: '📅' },
  { id: 4, name: 'Media', icon: '📸' }
];

const CreateListingPage = () => {
  const navigate = useNavigate();
  const { user } = useAuth();
  
  const [currentStep, setCurrentStep] = useState(1);
  const [loading, setLoading] = useState(false);
  const [categories, setCategories] = useState([]);
  const [errors, setErrors] = useState({});
  
  // Form data state
  const [formData, setFormData] = useState({
    // Step 1: Basic Info
    title: '',
    category_id: '',
    subcategory_id: '',
    description: '',
    
    // Step 2: Pricing
    price: '',
    currency: 'USD',
    session_duration: 60,
    package_deals: [],
    
    // Step 3: Availability
    is_online: true,
    is_in_person: false,
    location: '',
    city: '',
    state: '',
    country: '',
    latitude: null,
    longitude: null,
    availability_schedule: '',
    
    // Step 4: Media
    images: [],
    certifications: [],
    languages: ['English']
  });

  useEffect(() => {
    loadCategories();
    loadDraft();
  }, []);

  const loadCategories = async () => {
    try {
      const res = await listingAPI.getCategories();
      setCategories(res.data.categories || []);
    } catch (err) {
      console.error('Failed to load categories:', err);
    }
  };

  const loadDraft = () => {
    const draft = localStorage.getItem('listing_draft');
    if (draft) {
      try {
        const parsed = JSON.parse(draft);
        setFormData(parsed);
      } catch (err) {
        console.error('Failed to load draft:', err);
      }
    }
  };

  const saveDraft = () => {
    localStorage.setItem('listing_draft', JSON.stringify(formData));
  };

  const updateFormData = (field, value) => {
    setFormData(prev => ({ ...prev, [field]: value }));
    setErrors(prev => ({ ...prev, [field]: null }));
  };

  const validateStep = (step) => {
    const newErrors = {};
    
    if (step === 1) {
      if (!formData.title.trim()) newErrors.title = 'Title is required';
      if (!formData.category_id) newErrors.category_id = 'Category is required';
      if (!formData.description.trim()) newErrors.description = 'Description is required';
      if (formData.description.length < 50) newErrors.description = 'Description must be at least 50 characters';
    }
    
    if (step === 2) {
      if (!formData.price || formData.price <= 0) newErrors.price = 'Valid price is required';
      if (formData.price > 10000) newErrors.price = 'Price cannot exceed $10,000';
    }
    
    if (step === 3) {
      if (!formData.is_online && !formData.is_in_person) {
        newErrors.format = 'Select at least one session format';
      }
      if (formData.is_in_person && !formData.city) {
        newErrors.city = 'City is required for in-person sessions';
      }
    }
    
    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  const handleNext = () => {
    if (validateStep(currentStep)) {
      saveDraft();
      if (currentStep < 4) {
        setCurrentStep(currentStep + 1);
      } else {
        handlePreview();
      }
    }
  };

  const handleBack = () => {
    saveDraft();
    if (currentStep > 1) {
      setCurrentStep(currentStep - 1);
    } else {
      navigate(-1);
    }
  };

  const handlePreview = () => {
    // TODO: Show preview modal
    handleSubmit();
  };

  const handleSubmit = async () => {
    setLoading(true);
    
    try {
      // Upload images first
      const imageUrls = [];
      for (const img of formData.images) {
        if (img.file) {
          const formData = new FormData();
          formData.append('file', img.file);
          const res = await fileAPI.upload(formData);
          imageUrls.push(res.data.url);
        }
      }
      
      // Create listing
      const listingData = {
        ...formData,
        images: imageUrls,
        status: 'active'
      };
      
      const res = await listingAPI.createListing(listingData);
      
      // Clear draft
      localStorage.removeItem('listing_draft');
      
      // Navigate to listing detail
      navigate(`/listings/${res.data.id}`, {
        state: { message: 'Listing created successfully!' }
      });
      
    } catch (err) {
      console.error('Failed to create listing:', err);
      setErrors({
        submit: err.response?.data?.message || 'Failed to create listing. Please try again.'
      });
    } finally {
      setLoading(false);
    }
  };

  const handleImageUpload = async (source) => {
    try {
      const image = await Camera.getPhoto({
        quality: 80,
        allowEditing: true,
        resultType: CameraResultType.Uri,
        source: source
      });

      if (image.webPath) {
        const response = await fetch(image.webPath);
        const blob = await response.blob();
        const file = new File([blob], `image-${Date.now()}.jpg`, { type: 'image/jpeg' });
        
        updateFormData('images', [
          ...formData.images,
          { file, preview: image.webPath, id: Date.now() }
        ]);
      }
    } catch (err) {
      console.error('Failed to capture image:', err);
    }
  };

  const removeImage = (id) => {
    updateFormData('images', formData.images.filter(img => img.id !== id));
  };

  const addLanguage = (lang) => {
    if (!formData.languages.includes(lang)) {
      updateFormData('languages', [...formData.languages, lang]);
    }
  };

  const removeLanguage = (lang) => {
    updateFormData('languages', formData.languages.filter(l => l !== lang));
  };

  return (
    <div className="min-h-screen bg-gray-50 pb-24">
      {/* Header */}
      <div className="bg-white border-b sticky top-0 z-10">
        <div className="container-custom py-3">
          <div className="flex items-center justify-between mb-3">
            <button 
              onClick={handleBack}
              className="flex items-center text-gray-700 hover:text-gray-900"
            >
              <ChevronLeft className="w-5 h-5" />
              <span className="ml-1">Back</span>
            </button>
            
            <h1 className="text-lg font-semibold">Create Listing</h1>
            
            <button 
              onClick={saveDraft}
              className="text-sm text-indigo-600 hover:text-indigo-800"
            >
              Save Draft
            </button>
          </div>
          
          {/* Progress Steps */}
          <div className="flex items-center justify-between">
            {STEPS.map((step, idx) => (
              <React.Fragment key={step.id}>
                <div className="flex flex-col items-center">
                  <div className={`
                    w-10 h-10 rounded-full flex items-center justify-center
                    ${currentStep > step.id ? 'bg-green-500 text-white' : 
                      currentStep === step.id ? 'bg-indigo-600 text-white' : 
                      'bg-gray-200 text-gray-500'}
                  `}>
                    {currentStep > step.id ? (
                      <Check className="w-5 h-5" />
                    ) : (
                      <span className="text-lg">{step.icon}</span>
                    )}
                  </div>
                  <span className="text-xs mt-1 text-gray-600 text-center">
                    {step.name}
                  </span>
                </div>
                {idx < STEPS.length - 1 && (
                  <div className={`flex-1 h-0.5 mx-2 ${
                    currentStep > step.id ? 'bg-green-500' : 'bg-gray-200'
                  }`} />
                )}
              </React.Fragment>
            ))}
          </div>
        </div>
      </div>

      {/* Form Content */}
      <div className="container-custom py-6">
        {currentStep === 1 && (
          <Step1BasicInfo 
            formData={formData}
            updateFormData={updateFormData}
            errors={errors}
            categories={categories}
          />
        )}
        
        {currentStep === 2 && (
          <Step2Pricing 
            formData={formData}
            updateFormData={updateFormData}
            errors={errors}
          />
        )}
        
        {currentStep === 3 && (
          <Step3Availability 
            formData={formData}
            updateFormData={updateFormData}
            errors={errors}
          />
        )}
        
        {currentStep === 4 && (
          <Step4Media 
            formData={formData}
            updateFormData={updateFormData}
            errors={errors}
            handleImageUpload={handleImageUpload}
            removeImage={removeImage}
            addLanguage={addLanguage}
            removeLanguage={removeLanguage}
          />
        )}
      </div>

      {/* Footer Navigation */}
      <div className="fixed bottom-0 left-0 right-0 bg-white border-t shadow-lg z-20">
        <div className="container-custom py-4 flex items-center justify-between">
          <button 
            onClick={handleBack}
            className="btn-secondary flex items-center"
          >
            <ChevronLeft className="w-4 h-4 mr-2" />
            {currentStep === 1 ? 'Cancel' : 'Back'}
          </button>
          
          <div className="text-sm text-gray-600">
            Step {currentStep} of {STEPS.length}
          </div>
          
          <button 
            onClick={handleNext}
            disabled={loading}
            className="btn-primary flex items-center"
          >
            {loading ? 'Saving...' : currentStep === 4 ? 'Create Listing' : 'Next'}
            {!loading && currentStep < 4 && <ChevronRight className="w-4 h-4 ml-2" />}
          </button>
        </div>
      </div>
    </div>
  );
};

// Step 1: Basic Info
const Step1BasicInfo = ({ formData, updateFormData, errors, categories }) => {
  const selectedCategory = categories.find(c => c.id === formData.category_id);
  const subcategories = selectedCategory?.subcategories || [];
  
  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Basic Information</h2>
        
        {/* Title */}
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Listing Title *
          </label>
          <input 
            type="text"
            value={formData.title}
            onChange={(e) => updateFormData('title', e.target.value)}
            placeholder="e.g., Professional Life Coaching - Transform Your Life"
            className={`input ${errors.title ? 'border-red-500' : ''}`}
            maxLength={100}
          />
          {errors.title && <p className="text-red-500 text-sm mt-1">{errors.title}</p>}
          <p className="text-gray-500 text-xs mt-1">
            {formData.title.length}/100 characters
          </p>
        </div>
        
        {/* Category */}
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Category *
          </label>
          <select 
            value={formData.category_id}
            onChange={(e) => {
              updateFormData('category_id', e.target.value);
              updateFormData('subcategory_id', '');
            }}
            className={`input ${errors.category_id ? 'border-red-500' : ''}`}
          >
            <option value="">Select a category</option>
            {categories.map(cat => (
              <option key={cat.id} value={cat.id}>{cat.name}</option>
            ))}
          </select>
          {errors.category_id && <p className="text-red-500 text-sm mt-1">{errors.category_id}</p>}
        </div>
        
        {/* Subcategory */}
        {subcategories.length > 0 && (
          <div className="mb-4">
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Subcategory
            </label>
            <select 
              value={formData.subcategory_id}
              onChange={(e) => updateFormData('subcategory_id', e.target.value)}
              className="input"
            >
              <option value="">Select a subcategory (optional)</option>
              {subcategories.map(sub => (
                <option key={sub.id} value={sub.id}>{sub.name}</option>
              ))}
            </select>
          </div>
        )}
        
        {/* Description */}
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Description *
          </label>
          <textarea 
            value={formData.description}
            onChange={(e) => updateFormData('description', e.target.value)}
            placeholder="Describe your coaching service in detail. What makes you unique? What can clients expect?"
            className={`input min-h-[150px] ${errors.description ? 'border-red-500' : ''}`}
            maxLength={5000}
          />
          {errors.description && <p className="text-red-500 text-sm mt-1">{errors.description}</p>}
          <p className="text-gray-500 text-xs mt-1">
            {formData.description.length}/5000 characters (minimum 50)
          </p>
        </div>
      </div>
      
      {/* Tips Card */}
      <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
        <h3 className="font-semibold text-blue-900 mb-2">💡 Tips for a Great Listing</h3>
        <ul className="text-sm text-blue-800 space-y-1">
          <li>• Use a clear, descriptive title that highlights your expertise</li>
          <li>• Choose the most specific category for better visibility</li>
          <li>• Write a detailed description (at least 200 words recommended)</li>
          <li>• Mention your certifications and experience</li>
          <li>• Explain what makes your coaching approach unique</li>
        </ul>
      </div>
    </div>
  );
};

// Step 2: Pricing
const Step2Pricing = ({ formData, updateFormData, errors }) => {
  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Pricing</h2>
        
        {/* Price */}
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Hourly Rate (USD) *
          </label>
          <div className="relative">
            <DollarSign className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
            <input 
              type="number"
              value={formData.price}
              onChange={(e) => updateFormData('price', e.target.value)}
              placeholder="150"
              className={`input pl-10 ${errors.price ? 'border-red-500' : ''}`}
              min="0"
              max="10000"
              step="5"
            />
          </div>
          {errors.price && <p className="text-red-500 text-sm mt-1">{errors.price}</p>}
        </div>
        
        {/* Session Duration */}
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Standard Session Duration
          </label>
          <div className="grid grid-cols-3 gap-3">
            {[30, 60, 90].map(duration => (
              <button 
                key={duration}
                onClick={() => updateFormData('session_duration', duration)}
                className={`p-3 border-2 rounded-lg text-center ${
                  formData.session_duration === duration 
                    ? 'border-indigo-600 bg-indigo-50 text-indigo-700' 
                    : 'border-gray-200 hover:border-gray-300'
                }`}
              >
                <Clock className="w-5 h-5 mx-auto mb-1" />
                <div className="text-sm font-medium">{duration} min</div>
              </button>
            ))}
          </div>
        </div>
      </div>
      
      {/* Pricing Tips */}
      <div className="bg-green-50 border border-green-200 rounded-lg p-4">
        <h3 className="font-semibold text-green-900 mb-2">💰 Pricing Guidelines</h3>
        <ul className="text-sm text-green-800 space-y-1">
          <li>• Research competitor pricing in your category</li>
          <li>• Consider your experience level and certifications</li>
          <li>• Average coaching rates: $50-200/hour</li>
          <li>• You can always adjust pricing later</li>
        </ul>
      </div>
    </div>
  );
};

// Step 3: Availability
const Step3Availability = ({ formData, updateFormData, errors }) => {
  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Availability & Location</h2>
        
        {/* Session Format */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-3">
            Session Format *
          </label>
          <div className="space-y-3">
            <label className="flex items-center p-4 border-2 rounded-lg cursor-pointer hover:bg-gray-50">
              <input 
                type="checkbox"
                checked={formData.is_online}
                onChange={(e) => updateFormData('is_online', e.target.checked)}
                className="w-5 h-5 text-indigo-600"
              />
              <Video className="w-5 h-5 ml-3 text-indigo-600" />
              <div className="ml-3 flex-1">
                <div className="font-medium">Online Sessions</div>
                <div className="text-sm text-gray-600">Video calls via Zoom or similar</div>
              </div>
            </label>
            
            <label className="flex items-center p-4 border-2 rounded-lg cursor-pointer hover:bg-gray-50">
              <input 
                type="checkbox"
                checked={formData.is_in_person}
                onChange={(e) => updateFormData('is_in_person', e.target.checked)}
                className="w-5 h-5 text-indigo-600"
              />
              <Users className="w-5 h-5 ml-3 text-indigo-600" />
              <div className="ml-3 flex-1">
                <div className="font-medium">In-Person Sessions</div>
                <div className="text-sm text-gray-600">Meet clients at your location</div>
              </div>
            </label>
          </div>
          {errors.format && <p className="text-red-500 text-sm mt-2">{errors.format}</p>}
        </div>
        
        {/* Location (if in-person) */}
        {formData.is_in_person && (
          <>
            <div className="mb-4">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                City *
              </label>
              <div className="relative">
                <MapPin className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
                <input 
                  type="text"
                  value={formData.city}
                  onChange={(e) => updateFormData('city', e.target.value)}
                  placeholder="San Francisco"
                  className={`input pl-10 ${errors.city ? 'border-red-500' : ''}`}
                />
              </div>
              {errors.city && <p className="text-red-500 text-sm mt-1">{errors.city}</p>}
            </div>
            
            <div className="grid grid-cols-2 gap-4 mb-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  State/Province
                </label>
                <input 
                  type="text"
                  value={formData.state}
                  onChange={(e) => updateFormData('state', e.target.value)}
                  placeholder="CA"
                  className="input"
                />
              </div>
              
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Country
                </label>
                <input 
                  type="text"
                  value={formData.country}
                  onChange={(e) => updateFormData('country', e.target.value)}
                  placeholder="USA"
                  className="input"
                />
              </div>
            </div>
          </>
        )}
        
        {/* Availability Schedule */}
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Availability Schedule
          </label>
          <textarea 
            value={formData.availability_schedule}
            onChange={(e) => updateFormData('availability_schedule', e.target.value)}
            placeholder="e.g., Monday-Friday 9am-5pm PST, Weekends by appointment"
            className="input min-h-[80px]"
          />
          <p className="text-gray-500 text-xs mt-1">
            Describe your general availability (you can set specific times later)
          </p>
        </div>
      </div>
    </div>
  );
};

// Step 4: Media
const Step4Media = ({ 
  formData, 
  updateFormData, 
  errors, 
  handleImageUpload, 
  removeImage,
  addLanguage,
  removeLanguage 
}) => {
  const [newLanguage, setNewLanguage] = useState('');
  const [newCertification, setNewCertification] = useState('');
  
  const handleAddLanguage = () => {
    if (newLanguage.trim()) {
      addLanguage(newLanguage.trim());
      setNewLanguage('');
    }
  };
  
  const handleAddCertification = () => {
    if (newCertification.trim()) {
      updateFormData('certifications', [...formData.certifications, newCertification.trim()]);
      setNewCertification('');
    }
  };
  
  return (
    <div className="space-y-6">
      {/* Images */}
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Photos</h2>
        
        <div className="grid grid-cols-2 gap-4 mb-4">
          {formData.images.map(img => (
            <div key={img.id} className="relative aspect-square rounded-lg overflow-hidden border-2 border-gray-200">
              <img loading=\"lazy\" src={img.preview} alt="Listing" className="w-full h-full object-cover" />
              <button 
                onClick={() => removeImage(img.id)}
                className="absolute top-2 right-2 p-1 bg-red-500 text-white rounded-full hover:bg-red-600"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          ))}
          
          {formData.images.length < 10 && (
            <button 
              onClick={() => handleImageUpload(CameraSource.Photos)}
              className="aspect-square border-2 border-dashed border-gray-300 rounded-lg flex flex-col items-center justify-center hover:border-indigo-500 hover:bg-indigo-50"
            >
              <ImageIcon className="w-8 h-8 text-gray-400 mb-2" />
              <span className="text-sm text-gray-600">Add Photo</span>
            </button>
          )}
        </div>
        
        <div className="flex gap-2">
          <button 
            onClick={() => handleImageUpload(CameraSource.Camera)}
            className="btn-secondary flex-1 flex items-center justify-center"
          >
            <Upload className="w-4 h-4 mr-2" />
            Take Photo
          </button>
          <button 
            onClick={() => handleImageUpload(CameraSource.Photos)}
            className="btn-secondary flex-1 flex items-center justify-center"
          >
            <ImageIcon className="w-4 h-4 mr-2" />
            Choose Photo
          </button>
        </div>
        
        <p className="text-xs text-gray-500 mt-2">
          Add up to 10 photos. First photo will be the main listing image.
        </p>
      </div>
      
      {/* Languages */}
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Languages</h2>
        
        <div className="flex flex-wrap gap-2 mb-3">
          {formData.languages.map(lang => (
            <span key={lang} className="inline-flex items-center px-3 py-1 bg-indigo-100 text-indigo-800 rounded-full text-sm">
              <Globe className="w-3 h-3 mr-1" />
              {lang}
              {formData.languages.length > 1 && (
                <button onClick={() => removeLanguage(lang)} className="ml-2">
                  <X className="w-3 h-3" />
                </button>
              )}
            </span>
          ))}
        </div>
        
        <div className="flex gap-2">
          <input 
            type="text"
            value={newLanguage}
            onChange={(e) => setNewLanguage(e.target.value)}
            onKeyPress={(e) => e.key === 'Enter' && handleAddLanguage()}
            placeholder="Add a language"
            className="input flex-1"
          />
          <button onClick={handleAddLanguage} className="btn-secondary">
            <Plus className="w-4 h-4" />
          </button>
        </div>
      </div>
      
      {/* Certifications */}
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Certifications (Optional)</h2>
        
        <div className="space-y-2 mb-3">
          {formData.certifications.map((cert, idx) => (
            <div key={idx} className="flex items-start gap-2 p-2 bg-gray-50 rounded">
              <Award className="w-4 h-4 text-green-600 mt-0.5" />
              <span className="flex-1 text-sm">{cert}</span>
              <button 
                onClick={() => updateFormData('certifications', formData.certifications.filter((_, i) => i !== idx))}
                className="text-red-600"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            </div>
          ))}
        </div>
        
        <div className="flex gap-2">
          <input 
            type="text"
            value={newCertification}
            onChange={(e) => setNewCertification(e.target.value)}
            onKeyPress={(e) => e.key === 'Enter' && handleAddCertification()}
            placeholder="e.g., ICF Certified Professional Coach"
            className="input flex-1"
          />
          <button onClick={handleAddCertification} className="btn-secondary">
            <Plus className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
};

export default CreateListingPage;
