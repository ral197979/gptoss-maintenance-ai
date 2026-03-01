/**
 * Authentication Context
 * Version: 3.0.0
 * 
 * Manages user authentication state and provides auth methods
 */

import React, { createContext, useContext, useState, useEffect } from 'react';
import { authAPI, userAPI } from '../services/api';
import { storage } from '../utils/storage';
import { toast } from 'react-toastify';

const AuthContext = createContext(null);

// Storage-backed auth persistence (web: localStorage, native: Capacitor Preferences)
async function getStoredAuth() {
  const token = await storage.get('token');
  const refreshToken = await storage.get('refreshToken');
  const userRaw = await storage.get('user');
  return {
    token,
    refreshToken,
    user: userRaw ? JSON.parse(userRaw) : null
  };
}

async function setStoredAuth({ token, refreshToken, user }) {
  if (token) await storage.set('token', token);
  if (refreshToken) await storage.set('refreshToken', refreshToken);
  if (user) await storage.set('user', JSON.stringify(user));
}

async function clearStoredAuth() {
  await storage.remove('token');
  await storage.remove('refreshToken');
  await storage.remove('user');
}


export const useAuth = () => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within AuthProvider');
  }
  return context;
};

export const AuthProvider = ({ children }) => {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const [isAuthenticated, setIsAuthenticated] = useState(false);

  useEffect(() => {
    // Check if user is logged in on mount
    const token = localStorage.getItem('access_token');
    if (token) {
      loadUser();
    } else {
      setLoading(false);
    }
  }, []);

  const loadUser = async () => {
    try {
      const response = await userAPI.getProfile();
      setUser(response.data.user);
      setIsAuthenticated(true);
    } catch (error) {
      logout();
    } finally {
      setLoading(false);
    }
  };

  const login = async (email, password) => {
    try {
      const response = await authAPI.login({ email, password });
      const { access_token, refresh_token, user } = response.data;
      
      localStorage.setItem('access_token', access_token);
      localStorage.setItem('refresh_token', refresh_token);
      
      setUser(user);
      setIsAuthenticated(true);
      
      toast.success('Login successful!');
      return { success: true, user };
    } catch (error) {
      const message = error.response?.data?.error || 'Login failed';
      toast.error(message);
      return { success: false, error: message };
    }
  };

  const register = async (userData) => {
    try {
      const response = await authAPI.register(userData);
      const { access_token, refresh_token, user } = response.data;
      
      localStorage.setItem('access_token', access_token);
      localStorage.setItem('refresh_token', refresh_token);
      
      setUser(user);
      setIsAuthenticated(true);
      
      toast.success('Registration successful!');
      return { success: true, user };
    } catch (error) {
      const message = error.response?.data?.error || 'Registration failed';
      toast.error(message);
      return { success: false, error: message };
    }
  };

  const logout = async () => {
    try {
      await authAPI.logout();
    } catch (e) {
      // Ignore logout API errors — clear local state regardless
    }
    setUser(null);
    setIsAuthenticated(false);
    localStorage.removeItem('access_token');
    localStorage.removeItem('refresh_token');
    await clearStoredAuth();
  };

  const updateProfile = async (data) => {
    try {
      const response = await userAPI.updateProfile(data);
      setUser(response.data.user);
      toast.success('Profile updated successfully');
      return { success: true };
    } catch (error) {
      const message = error.response?.data?.error || 'Update failed';
      toast.error(message);
      return { success: false, error: message };
    }
  };

  const forgotPassword = async (email) => {
    try {
      await authAPI.forgotPassword(email);
      toast.success('Password reset email sent');
      return { success: true };
    } catch (error) {
      const message = error.response?.data?.error || 'Request failed';
      toast.error(message);
      return { success: false, error: message };
    }
  };

  const resetPassword = async (token, password) => {
    try {
      await authAPI.resetPassword({ token, password });
      toast.success('Password reset successful');
      return { success: true };
    } catch (error) {
      const message = error.response?.data?.error || 'Reset failed';
      toast.error(message);
      return { success: false, error: message };
    }
  };

  const enable2FA = async () => {
    try {
      const response = await authAPI.enable2FA();
      return { success: true, data: response.data };
    } catch (error) {
      const message = error.response?.data?.error || 'Failed to enable 2FA';
      toast.error(message);
      return { success: false, error: message };
    }
  };

  const verify2FA = async (code) => {
    try {
      await authAPI.verify2FA(code);
      toast.success('2FA enabled successfully');
      await loadUser();
      return { success: true };
    } catch (error) {
      const message = error.response?.data?.error || 'Verification failed';
      toast.error(message);
      return { success: false, error: message };
    }
  };

  const value = {
    user,
    loading,
    isAuthenticated,
    login,
    register,
    logout,
    updateProfile,
    forgotPassword,
    resetPassword,
    enable2FA,
    verify2FA,
    loadUser,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
};

export default AuthContext;
