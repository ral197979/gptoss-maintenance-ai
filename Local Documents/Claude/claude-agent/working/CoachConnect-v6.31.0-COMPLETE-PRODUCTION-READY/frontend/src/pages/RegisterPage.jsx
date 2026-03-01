import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import Button from '../components/common/Button';

const RegisterPage = () => {
  const [formData, setFormData] = useState({ email: '', password: '', first_name: '', last_name: '', role: 'customer' });
  const [loading, setLoading] = useState(false);
  const { register } = useAuth();
  const navigate = useNavigate();

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    const result = await register(formData);
    setLoading(false);
    if (result.success) navigate('/dashboard');
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-gray-50 py-12 px-4"><div className="max-w-md w-full card"><h2 className="text-center text-3xl font-bold mb-8">Create your account</h2><form onSubmit={handleSubmit} className="space-y-6"><div><label className="block text-sm font-medium mb-2">First Name</label><input type="text" required value={formData.first_name} onChange={(e) => setFormData({...formData, first_name: e.target.value})} className="input" /></div><div><label className="block text-sm font-medium mb-2">Last Name</label><input type="text" required value={formData.last_name} onChange={(e) => setFormData({...formData, last_name: e.target.value})} className="input" /></div><div><label className="block text-sm font-medium mb-2">Email</label><input type="email" required value={formData.email} onChange={(e) => setFormData({...formData, email: e.target.value})} className="input" /></div><div><label className="block text-sm font-medium mb-2">Password</label><input type="password" required value={formData.password} onChange={(e) => setFormData({...formData, password: e.target.value})} className="input" /></div><div><label className="block text-sm font-medium mb-2">I want to be a</label><select value={formData.role} onChange={(e) => setFormData({...formData, role: e.target.value})} className="input"><option value="customer">Customer</option><option value="provider">Provider</option></select></div><Button type="submit" className="w-full" loading={loading}>Sign up</Button></form><p className="text-center text-sm text-gray-600 mt-4">Already have an account? <Link to="/login" className="text-primary-600 hover:underline">Sign in</Link></p></div></div>
  );
};

export default RegisterPage;
