import React, { createContext, useContext, useState, useEffect } from 'react';
import api from '../services/api';

const TenantContext = createContext();

export const useTenant = () => {
  const context = useContext(TenantContext);
  if (!context) throw new Error('useTenant must be used within TenantProvider');
  return context;
};

export const TenantProvider = ({ children }) => {
  const [tenant, setTenant] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchTenant();
  }, []);

  const fetchTenant = async () => {
    try {
      const response = await api.get('/api/tenants/current');
      setTenant(response.data.tenant);
    } catch (error) {
      console.error('Failed to fetch tenant:', error);
    } finally {
      setLoading(false);
    }
  };

  const updateBranding = async (branding) => {
    const response = await api.put('/api/tenants/current/branding', branding);
    setTenant(response.data.tenant);
  };

  const getBrandColors = () => ({
    primary: tenant?.branding?.primary_color || '#667eea',
    secondary: tenant?.branding?.secondary_color || '#764ba2'
  });

  return (
    <TenantContext.Provider value={{ tenant, loading, updateBranding, getBrandColors }}>
      {children}
    </TenantContext.Provider>
  );
};
