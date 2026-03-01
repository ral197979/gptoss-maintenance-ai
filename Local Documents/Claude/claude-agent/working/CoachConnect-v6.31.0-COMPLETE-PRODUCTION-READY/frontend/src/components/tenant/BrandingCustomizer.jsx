import React, { useState } from 'react';
import { Palette, Upload, Save } from 'lucide-react';
import { useTenant } from '../../contexts/TenantContext';

const BrandingCustomizer = () => {
  const { tenant, updateBranding } = useTenant();
  const [branding, setBranding] = useState({
    logo_url: tenant?.branding?.logo_url || '',
    primary_color: tenant?.branding?.primary_color || '#667eea',
    secondary_color: tenant?.branding?.secondary_color || '#764ba2'
  });
  const [saving, setSaving] = useState(false);

  const handleSave = async () => {
    setSaving(true);
    try {
      await updateBranding(branding);
      alert('Branding updated successfully!');
    } catch (error) {
      alert('Failed to update branding');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
      <div className="flex items-center gap-2 mb-6">
        <Palette className="w-6 h-6 text-blue-500" />
        <h2 className="text-2xl font-bold">Brand Customization</h2>
      </div>

      <div className="space-y-6">
        {/* Logo Upload */}
        <div>
          <label className="block text-sm font-medium mb-2">Logo URL</label>
          <input
            type="text"
            value={branding.logo_url}
            onChange={(e) => setBranding({...branding, logo_url: e.target.value})}
            placeholder="https://example.com/logo.png"
            className="w-full px-4 py-2 border rounded-lg"
          />
          {branding.logo_url && (
            <img src={branding.logo_url} alt="Logo Preview" className="mt-2 h-16" />
          )}
        </div>

        {/* Primary Color */}
        <div>
          <label className="block text-sm font-medium mb-2">Primary Color</label>
          <div className="flex gap-4">
            <input
              type="color"
              value={branding.primary_color}
              onChange={(e) => setBranding({...branding, primary_color: e.target.value})}
              className="w-20 h-12 rounded cursor-pointer"
            />
            <input
              type="text"
              value={branding.primary_color}
              onChange={(e) => setBranding({...branding, primary_color: e.target.value})}
              className="flex-1 px-4 py-2 border rounded-lg"
            />
          </div>
        </div>

        {/* Secondary Color */}
        <div>
          <label className="block text-sm font-medium mb-2">Secondary Color</label>
          <div className="flex gap-4">
            <input
              type="color"
              value={branding.secondary_color}
              onChange={(e) => setBranding({...branding, secondary_color: e.target.value})}
              className="w-20 h-12 rounded cursor-pointer"
            />
            <input
              type="text"
              value={branding.secondary_color}
              onChange={(e) => setBranding({...branding, secondary_color: e.target.value})}
              className="flex-1 px-4 py-2 border rounded-lg"
            />
          </div>
        </div>

        {/* Save Button */}
        <button
          onClick={handleSave}
          disabled={saving}
          className="w-full flex items-center justify-center gap-2 px-6 py-3 bg-blue-500 text-white rounded-lg hover:bg-blue-600 disabled:opacity-50"
        >
          <Save className="w-5 h-5" />
          {saving ? 'Saving...' : 'Save Changes'}
        </button>
      </div>
    </div>
  );
};

export default BrandingCustomizer;
