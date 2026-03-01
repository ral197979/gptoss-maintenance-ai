import React, { useState, useEffect } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Fingerprint } from 'lucide-react';
import { useAuth } from '../contexts/AuthContext';
import { biometricAuth } from '../utils/biometricAuth';
import Button from '../components/common/Button';

const LoginPage = () => {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [biometricAvailable, setBiometricAvailable] = useState(false);
  const { login } = useAuth();
  const navigate = useNavigate();

  // Check if biometric is available
  useEffect(() => {
    const checkBiometric = async () => {
      const available = await biometricAuth.checkAvailability();
      setBiometricAvailable(available && biometricAuth.isBiometricLoginEnabled());
    };
    checkBiometric();
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    const result = await login(email, password);
    setLoading(false);
    if (result.success) navigate('/dashboard');
  };

  const handleBiometricLogin = async () => {
    try {
      setLoading(true);
      const authenticated = await biometricAuth.authenticate('Login to CoachConnect');
      
      if (authenticated.success) {
        const credentials = await biometricAuth.getCredentials();
        if (credentials) {
          const result = await login(credentials.username, credentials.password);
          if (result.success) {
            navigate('/dashboard');
          }
        }
      }
    } catch (error) {
      console.error('Biometric login failed:', error);
      alert('Biometric login failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-gray-50 dark:bg-gray-900 py-12 px-4">
      <div className="max-w-md w-full card dark:bg-gray-800">
        <h2 className="text-center text-3xl font-bold mb-8 dark:text-white">Sign in to your account</h2>
        
        <form onSubmit={handleSubmit} className="space-y-6">
          <div>
            <label className="block text-sm font-medium mb-2 dark:text-gray-300">Email</label>
            <input 
              type="email" 
              required 
              value={email} 
              onChange={(e) => setEmail(e.target.value)} 
              className="input dark:bg-gray-700 dark:border-gray-600 dark:text-white" 
            />
          </div>
          
          <div>
            <label className="block text-sm font-medium mb-2 dark:text-gray-300">Password</label>
            <input 
              type="password" 
              required 
              value={password} 
              onChange={(e) => setPassword(e.target.value)} 
              className="input dark:bg-gray-700 dark:border-gray-600 dark:text-white" 
            />
          </div>
          
          <div className="flex items-center justify-between">
            <Link to="/forgot-password" className="text-sm text-primary-600 hover:underline dark:text-primary-400">
              Forgot password?
            </Link>
          </div>
          
          <Button type="submit" className="w-full" loading={loading}>
            Sign in
          </Button>
        </form>

        {biometricAvailable && (
          <>
            <div className="relative my-6">
              <div className="absolute inset-0 flex items-center">
                <div className="w-full border-t border-gray-300 dark:border-gray-600"></div>
              </div>
              <div className="relative flex justify-center text-sm">
                <span className="px-2 bg-white dark:bg-gray-800 text-gray-500 dark:text-gray-400">Or</span>
              </div>
            </div>

            <button
              onClick={handleBiometricLogin}
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 px-6 py-3 border border-gray-300 dark:border-gray-600 rounded-lg text-gray-700 dark:text-gray-300 hover:bg-gray-50 dark:hover:bg-gray-700 transition-colors disabled:opacity-50"
            >
              <Fingerprint className="w-5 h-5" />
              {biometricAuth.getBiometricLabel()}
            </button>
          </>
        )}
        
        <p className="text-center text-sm text-gray-600 dark:text-gray-400 mt-4">
          Don't have an account?{' '}
          <Link to="/register" className="text-primary-600 hover:underline dark:text-primary-400">
            Sign up
          </Link>
        </p>
      </div>
    </div>
  );
};

export default LoginPage;
