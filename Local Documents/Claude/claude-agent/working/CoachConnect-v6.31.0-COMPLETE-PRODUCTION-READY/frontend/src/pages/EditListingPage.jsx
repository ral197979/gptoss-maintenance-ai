/**
 * EditListingPage Component - CoachConnect v5.0.2
 * Edit existing listing using same multi-step form as create
 */

import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { 
  ChevronLeft, ChevronRight, Check, X, Upload, MapPin, 
  DollarSign, Calendar, Clock, Image as ImageIcon, Award,
  Globe, Video, Users, Plus, Trash2, AlertTriangle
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

const EditListingPage = () => {
  const { id } = useParams();
  const navigate = useNavigate();
  const { user } = useAuth();
  
  const [currentStep, setCurrentStep] = useState(1);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [categories, setCategories] = useState([]);
  const [errors, setErrors] = useState({});
  const [hasChanges, setHasChanges] = useState(false);
  const [showDeleteModal, setShowDeleteModal] = useState(false);
  
  const [formData, setFormData] = useState({
    title: '',
    category_id: '',
    subcategory_id: '',
    description: '',
    price: '',
    currency: 'USD',
    session_duration: 60,
    package_deals: [],
    is_online: true,
    is_in_person: false,
    location: '',
    city: '',
    state: '',
    country: '',
    latitude: null,
    longitude: null,
    availability_schedule: '',
    images: [],
    certifications: [],
    languages: ['English'],
    status: 'active'
  });

  useEffect(() => {
    loadCategories();
    loadListing();
  }, [id]);

  const loadCategories = async () => {
    try {
      const res = await listingAPI.getCategories();
      setCategories(res.data.categories || []);
    } catch (err) {
      console.error('Failed to load categories:', err);
    }
  };

  const loadListing = async () => {
    setLoading(true);
    try {
      const res = await listingAPI.getListing(id);
      const listing = res.data;
      
      // Check if user owns this listing
      if (listing.provider_id !== user?.id) {
        navigate('/dashboard');
        return;
      }
      
      // Convert listing data to form format
      setFormData({
        title: listing.title || '',
        category_id: listing.category_id || '',
        subcategory_id: listing.subcategory_id || '',
        description: listing.description || '',
        price: listing.price || '',
        currency: listing.currency || 'USD',
        session_duration: listing.session_duration || 60,
        package_deals: listing.package_deals || [],
        is_online: listing.is_online || false,
        is_in_person: listing.is_in_person || false,
        location: listing.location || '',
        city: listing.city || '',
        state: listing.state || '',
        country: listing.country || '',
        latitude: listing.latitude || null,
        longitude: listing.longitude || null,
        availability_schedule: listing.availability_schedule || '',
        images: (listing.images || []).map((url, idx) => ({
          id: `existing-${idx}`,
          preview: url,
          existing: true,
          url
        })),
        certifications: listing.certifications || [],
        languages: listing.languages || ['English'],
        status: listing.status || 'active'
      });
      
      setLoading(false);
    } catch (err) {
      console.error('Failed to load listing:', err);
      setErrors({ load: 'Failed to load listing' });
      setLoading(false);
    }
  };

  const updateFormData = (field, value) => {
    setFormData(prev => ({ ...prev, [field]: value }));
    setErrors(prev => ({ ...prev, [field]: null }));
    setHasChanges(true);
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
      if (currentStep < 4) {
        setCurrentStep(currentStep + 1);
      } else {
        handleSubmit();
      }
    }
  };

  const handleBack = () => {
    if (currentStep > 1) {
      setCurrentStep(currentStep - 1);
    } else {
      if (hasChanges) {
        if (window.confirm('You have unsaved changes. Are you sure you want to leave?')) {
          navigate(`/listings/${id}`);
        }
      } else {
        navigate(`/listings/${id}`);
      }
    }
  };

  const handleSubmit = async () => {
    setSaving(true);
    
    try {
      // Upload new images
      const imageUrls = [];
      for (const img of formData.images) {
        if (img.existing) {
          imageUrls.push(img.url);
        } else if (img.file) {
          const fd = new FormData();
          fd.append('file', img.file);
          const res = await fileAPI.upload(fd);
          imageUrls.push(res.data.url);
        }
      }
      
      // Update listing
      const listingData = {
        ...formData,
        images: imageUrls
      };
      
      await listingAPI.updateListing(id, listingData);
      
      // Navigate back to listing detail
      navigate(`/listings/${id}`, {
        state: { message: 'Listing updated successfully!' }
      });
      
    } catch (err) {
      console.error('Failed to update listing:', err);
      setErrors({
        submit: err.response?.data?.message || 'Failed to update listing. Please try again.'
      });
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    try {
      await listingAPI.deleteListing(id);
      navigate('/dashboard', {
        state: { message: 'Listing deleted successfully' }
      });
    } catch (err) {
      console.error('Failed to delete listing:', err);
      alert('Failed to delete listing. Please try again.');
    }
  };

  const handleToggleStatus = async () => {
    const newStatus = formData.status === 'active' ? 'inactive' : 'active';
    try {
      await listingAPI.updateListing(id, { status: newStatus });
      setFormData(prev => ({ ...prev, status: newStatus }));
      alert(`Listing ${newStatus === 'active' ? 'published' : 'unpublished'} successfully`);
    } catch (err) {
      console.error('Failed to toggle status:', err);
      alert('Failed to update listing status');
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

  if (loading) {
    return (
      <div className="container-custom py-8">
        <div className="animate-pulse space-y-4">
          <div className="h-8 bg-gray-200 rounded w-1/2"></div>
          <div className="h-64 bg-gray-200 rounded"></div>
        </div>
      </div>
    );
  }

  if (errors.load) {
    return (
      <div className="container-custom py-8">
        <div className="text-center py-16">
          <X className="w-16 h-16 text-red-500 mx-auto mb-4" />
          <h2 className="text-xl font-semibold text-gray-900 mb-2">Failed to Load Listing</h2>
          <p className="text-gray-600 mb-6">{errors.load}</p>
          <button onClick={() => navigate('/dashboard')} className="btn-primary">
            Back to Dashboard
          </button>
        </div>
      </div>
    );
  }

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
            
            <h1 className="text-lg font-semibold">Edit Listing</h1>
            
            <button 
              onClick={() => setShowDeleteModal(true)}
              className="text-sm text-red-600 hover:text-red-800"
            >
              Delete
            </button>
          </div>
          
          {/* Status Toggle */}
          <div className="mb-3">
            <button 
              onClick={handleToggleStatus}
              className={`w-full p-2 rounded-lg text-sm font-medium ${
                formData.status === 'active' 
                  ? 'bg-green-100 text-green-800' 
                  : 'bg-gray-100 text-gray-800'
              }`}
            >
              {formData.status === 'active' ? '✓ Published' : '○ Unpublished'} - Click to {formData.status === 'active' ? 'Unpublish' : 'Publish'}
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

      {/* Form Content - Reuse same components as CreateListingPage */}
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
            disabled={saving}
            className="btn-primary flex items-center"
          >
            {saving ? 'Saving...' : currentStep === 4 ? 'Save Changes' : 'Next'}
            {!saving && currentStep < 4 && <ChevronRight className="w-4 h-4 ml-2" />}
          </button>
        </div>
      </div>

      {/* Delete Confirmation Modal */}
      {showDeleteModal && (
        <div className="fixed inset-0 bg-black bg-opacity-50 z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-lg max-w-md w-full p-6">
            <div className="flex items-center text-red-600 mb-4">
              <AlertTriangle className="w-6 h-6 mr-2" />
              <h3 className="text-lg font-semibold">Delete Listing?</h3>
            </div>
            <p className="text-gray-600 mb-6">
              This action cannot be undone. Are you sure you want to delete this listing permanently?
            </p>
            <div className="flex gap-3">
              <button 
                onClick={() => setShowDeleteModal(false)}
                className="btn-secondary flex-1"
              >
                Cancel
              </button>
              <button 
                onClick={handleDelete}
                className="flex-1 bg-red-600 text-white px-4 py-2 rounded-lg hover:bg-red-700"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

// Import same step components from CreateListingPage
// (In production, these would be in a shared components file)

const Step1BasicInfo = ({ formData, updateFormData, errors, categories }) => {
  const selectedCategory = categories.find(c => c.id === formData.category_id);
  const subcategories = selectedCategory?.subcategories || [];
  
  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Basic Information</h2>
        
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Listing Title *
          </label>
          <input 
            type="text"
            value={formData.title}
            onChange={(e) => updateFormData('title', e.target.value)}
            className={`input ${errors.title ? 'border-red-500' : ''}`}
            maxLength={100}
          />
          {errors.title && <p className="text-red-500 text-sm mt-1">{errors.title}</p>}
        </div>
        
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
        
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Description *
          </label>
          <textarea 
            value={formData.description}
            onChange={(e) => updateFormData('description', e.target.value)}
            className={`input min-h-[150px] ${errors.description ? 'border-red-500' : ''}`}
            maxLength={5000}
          />
          {errors.description && <p className="text-red-500 text-sm mt-1">{errors.description}</p>}
        </div>
      </div>
    </div>
  );
};

const Step2Pricing = ({ formData, updateFormData, errors }) => {
  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Pricing</h2>
        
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
              className={`input pl-10 ${errors.price ? 'border-red-500' : ''}`}
            />
          </div>
          {errors.price && <p className="text-red-500 text-sm mt-1">{errors.price}</p>}
        </div>
        
        <div className="mb-4">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Standard Session Duration
          </label>
          <div className="grid grid-cols-3 gap-3">
            {[30, 60, 90].map(duration => (
              <button 
                key={duration}
                onClick={() => updateFormData('session_duration', duration)}
                className={`p-3 border-2 rounded-lg ${
                  formData.session_duration === duration 
                    ? 'border-indigo-600 bg-indigo-50' 
                    : 'border-gray-200'
                }`}
              >
                {duration} min
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

const Step3Availability = ({ formData, updateFormData, errors }) => {
  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Availability & Location</h2>
        
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-3">
            Session Format *
          </label>
          <div className="space-y-3">
            <label className="flex items-center p-4 border-2 rounded-lg">
              <input 
                type="checkbox"
                checked={formData.is_online}
                onChange={(e) => updateFormData('is_online', e.target.checked)}
                className="w-5 h-5"
              />
              <Video className="w-5 h-5 ml-3" />
              <span className="ml-3">Online Sessions</span>
            </label>
            
            <label className="flex items-center p-4 border-2 rounded-lg">
              <input 
                type="checkbox"
                checked={formData.is_in_person}
                onChange={(e) => updateFormData('is_in_person', e.target.checked)}
                className="w-5 h-5"
              />
              <Users className="w-5 h-5 ml-3" />
              <span className="ml-3">In-Person Sessions</span>
            </label>
          </div>
        </div>
        
        {formData.is_in_person && (
          <div className="mb-4">
            <label className="block text-sm font-medium text-gray-700 mb-2">
              City *
            </label>
            <input 
              type="text"
              value={formData.city}
              onChange={(e) => updateFormData('city', e.target.value)}
              className={`input ${errors.city ? 'border-red-500' : ''}`}
            />
            {errors.city && <p className="text-red-500 text-sm mt-1">{errors.city}</p>}
          </div>
        )}
      </div>
    </div>
  );
};

const Step4Media = ({ formData, updateFormData, errors, handleImageUpload, removeImage, addLanguage, removeLanguage }) => {
  const [newLanguage, setNewLanguage] = useState('');
  
  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Photos</h2>
        
        <div className="grid grid-cols-2 gap-4 mb-4">
          {formData.images.map(img => (
            <div key={img.id} className="relative aspect-square rounded-lg overflow-hidden border-2">
              <img loading=\"lazy\" src={img.preview} alt="Listing" className="w-full h-full object-cover" />
              <button 
                onClick={() => removeImage(img.id)}
                className="absolute top-2 right-2 p-1 bg-red-500 text-white rounded-full"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          ))}
          
          {formData.images.length < 10 && (
            <button 
              onClick={() => handleImageUpload(CameraSource.Photos)}
              className="aspect-square border-2 border-dashed rounded-lg flex flex-col items-center justify-center"
            >
              <ImageIcon className="w-8 h-8 mb-2" />
              <span className="text-sm">Add Photo</span>
            </button>
          )}
        </div>
      </div>
      
      <div className="card">
        <h2 className="text-xl font-semibold mb-4">Languages</h2>
        
        <div className="flex flex-wrap gap-2 mb-3">
          {formData.languages.map(lang => (
            <span key={lang} className="inline-flex items-center px-3 py-1 bg-indigo-100 rounded-full">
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
            onKeyPress={(e) => {
              if (e.key === 'Enter' && newLanguage.trim()) {
                addLanguage(newLanguage.trim());
                setNewLanguage('');
              }
            }}
            placeholder="Add a language"
            className="input flex-1"
          />
          <button 
            onClick={() => {
              if (newLanguage.trim()) {
                addLanguage(newLanguage.trim());
                setNewLanguage('');
              }
            }} 
            className="btn-secondary"
          >
            <Plus className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
};

export default EditListingPage;
