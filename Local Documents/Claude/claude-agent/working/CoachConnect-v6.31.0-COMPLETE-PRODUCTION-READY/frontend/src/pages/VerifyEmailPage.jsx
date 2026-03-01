/**
 * VerifyEmailPage Component - CoachConnect v5.0.6
 * Email verification page with token validation
 */

import React, { useState, useEffect } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import { 
  Mail,
  CheckCircle,
  XCircle,
  Loader,
  Send,
  AlertCircle
} from 'lucide-react';
import { authAPI } from '../services/api';

const VerifyEmailPage = () => {
  const { token } = useParams();
  const navigate = useNavigate();
  
  const [verifying, setVerifying] = useState(true);
  const [verified, setVerified] = useState(false);
  const [error, setError] = useState(null);
  const [resending, setResending] = useState(false);
  const [resent, setResent] = useState(false);

  // Verify email on mount
  useEffect(() => {
    const verifyEmail = async () => {
      if (!token) {
        setVerifying(false);
        setError('Invalid or missing verification token');
        return;
      }

      try {
        setVerifying(true);
        setError(null);
        
        await authAPI.verifyEmail(token);
        
        setVerified(true);
        
        // Redirect to login after 5 seconds
        setTimeout(() => {
          navigate('/login');
        }, 5000);
      } catch (err) {
        console.error('Error verifying email:', err);
        setError(err.response?.data?.message || 'Failed to verify email. The link may have expired.');
      } finally {
        setVerifying(false);
      }
    };

    verifyEmail();
  }, [token, navigate]);

  // Resend verification email
  const handleResend = async () => {
    try {
      setResending(true);
      
      await authAPI.resendVerification();
      
      setResent(true);
      
      // Hide success message after 5 seconds
      setTimeout(() => {
        setResent(false);
      }, 5000);
    } catch (err) {
      console.error('Error resending verification:', err);
      alert(err.response?.data?.message || 'Failed to resend verification email');
    } finally {
      setResending(false);
    }
  };

  // Verifying state
  if (verifying) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="w-full max-w-md">
          <div className="bg-white rounded-lg shadow-md p-8 text-center">
            <div className="bg-indigo-100 text-indigo-600 w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4">
              <Loader className="w-8 h-8 animate-spin" />
            </div>
            
            <h1 className="text-2xl font-bold text-gray-900 mb-3">
              Verifying Your Email
            </h1>
            
            <p className="text-gray-600">
              Please wait while we verify your email address...
            </p>
          </div>
        </div>
      </div>
    );
  }

  // Success state
  if (verified) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="w-full max-w-md">
          <div className="bg-white rounded-lg shadow-md p-8 text-center">
            <div className="bg-green-100 text-green-600 w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4">
              <CheckCircle className="w-8 h-8" />
            </div>
            
            <h1 className="text-2xl font-bold text-gray-900 mb-3">
              Email Verified Successfully!
            </h1>
            
            <p className="text-gray-600 mb-6">
              Your email has been verified. You can now access all features of your account.
            </p>
            
            <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mb-6">
              <p className="text-sm text-blue-800">
                Redirecting to login page in 5 seconds...
              </p>
            </div>
            
            <button
              onClick={() => navigate('/login')}
              className="w-full bg-indigo-600 text-white px-6 py-3 rounded-lg hover:bg-indigo-700 transition-colors font-medium mb-3"
            >
              Go to Login Now
            </button>
            
            <button
              onClick={() => navigate('/dashboard')}
              className="w-full bg-gray-200 text-gray-800 px-6 py-3 rounded-lg hover:bg-gray-300 transition-colors font-medium"
            >
              Go to Dashboard
            </button>
          </div>
        </div>
      </div>
    );
  }

  // Error state
  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
      <div className="w-full max-w-md">
        <div className="bg-white rounded-lg shadow-md p-8">
          <div className="text-center mb-6">
            <div className="bg-red-100 text-red-600 w-16 h-16 rounded-full flex items-center justify-center mx-auto mb-4">
              <XCircle className="w-8 h-8" />
            </div>
            
            <h1 className="text-2xl font-bold text-gray-900 mb-3">
              Verification Failed
            </h1>
            
            <p className="text-gray-600 mb-4">
              {error || 'We could not verify your email address.'}
            </p>
            
            {error && error.includes('expired') && (
              <p className="text-sm text-gray-600 mb-6">
                Your verification link may have expired. 
                Please request a new one.
              </p>
            )}
          </div>

          {resent && (
            <div className="bg-green-50 border border-green-200 rounded-lg p-4 mb-6 flex items-start gap-3">
              <CheckCircle className="w-5 h-5 text-green-600 mt-0.5 flex-shrink-0" />
              <div className="flex-1">
                <p className="text-green-800 text-sm font-medium">
                  Verification email sent!
                </p>
                <p className="text-green-700 text-xs mt-1">
                  Please check your inbox and click the verification link.
                </p>
              </div>
            </div>
          )}

          <div className="space-y-3">
            <button
              onClick={handleResend}
              disabled={resending}
              className="w-full bg-indigo-600 text-white px-6 py-3 rounded-lg hover:bg-indigo-700 transition-colors font-medium flex items-center justify-center gap-2 disabled:bg-indigo-400 disabled:cursor-not-allowed"
            >
              {resending ? (
                <>
                  <Loader className="w-5 h-5 animate-spin" />
                  Sending...
                </>
              ) : (
                <>
                  <Send className="w-5 h-5" />
                  Resend Verification Email
                </>
              )}
            </button>
            
            <button
              onClick={() => navigate('/login')}
              className="w-full bg-gray-200 text-gray-800 px-6 py-3 rounded-lg hover:bg-gray-300 transition-colors font-medium"
            >
              Back to Login
            </button>
          </div>

          <div className="mt-6 bg-blue-50 border border-blue-200 rounded-lg p-4">
            <div className="flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-blue-600 mt-0.5 flex-shrink-0" />
              <div className="flex-1">
                <p className="text-sm text-blue-800 font-medium mb-1">
                  Tips for successful verification:
                </p>
                <ul className="text-xs text-blue-700 space-y-1 list-disc list-inside">
                  <li>Check your spam/junk folder</li>
                  <li>Make sure you're using the latest email</li>
                  <li>Click the link from the same device/browser</li>
                  <li>Contact support if issues persist</li>
                </ul>
              </div>
            </div>
          </div>

          <div className="mt-6 text-center text-sm text-gray-600">
            <p>
              Need help?{' '}
              <a 
                href="mailto:support@coachconnect.com" 
                className="text-indigo-600 hover:text-indigo-700 font-medium"
              >
                Contact Support
              </a>
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default VerifyEmailPage;
