/**
 * ReferralProgramPage - User Referral Dashboard
 * CoachConnect v6.0.0
 */

import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  Gift, Users, DollarSign, TrendingUp, Copy, Share2, 
  Check, Mail, MessageCircle, Facebook, Twitter 
} from 'lucide-react';
import referralAPI from '../services/referralAPI';
import { useAuth } from '../contexts/AuthContext';

const ReferralProgramPage = () => {
  const { user } = useAuth();
  const navigate = useNavigate();
  
  const [referralData, setReferralData] = useState(null);
  const [referrals, setReferrals] = useState([]);
  const [rewards, setRewards] = useState(null);
  const [loading, setLoading] = useState(true);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!user) {
      navigate('/login');
      return;
    }
    loadReferralData();
    loadReferrals();
    loadRewards();
  }, [user]);

  const loadReferralData = async () => {
    try {
      const data = await referralAPI.getMyReferralCode();
      setReferralData(data);
    } catch (err) {
      console.error('Error loading referral data:', err);
    } finally {
      setLoading(false);
    }
  };

  const loadReferrals = async () => {
    try {
      const data = await referralAPI.getMyReferrals();
      setReferrals(data.referrals);
    } catch (err) {
      console.error('Error loading referrals:', err);
    }
  };

  const loadRewards = async () => {
    try {
      const data = await referralAPI.getMyRewards();
      setRewards(data);
    } catch (err) {
      console.error('Error loading rewards:', err);
    }
  };

  const handleCopyCode = async () => {
    const result = await referralAPI.copyReferralUrl(referralData.referral_code);
    if (result.success) {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleShare = async () => {
    await referralAPI.shareReferralCode(referralData.referral_code);
  };

  if (loading) {
    return (
      <div className="container-custom py-8">
        <div className="animate-pulse space-y-4">
          <div className="h-32 bg-gray-200 rounded-lg"></div>
          <div className="h-64 bg-gray-200 rounded-lg"></div>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-gray-50 dark:bg-gray-900 min-h-screen">
      {/* Header */}
      <div className="bg-gradient-to-r from-blue-500 to-purple-600 text-white">
        <div className="container-custom py-12">
          <div className="flex items-center gap-3 mb-4">
            <Gift className="w-10 h-10" />
            <h1 className="text-4xl font-bold">Referral Program</h1>
          </div>
          <p className="text-xl text-blue-100 mb-6">
            Refer friends and earn rewards! Get $10 credit for each friend who books their first session.
          </p>
          
          {/* Stats Cards */}
          {referralData && (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mt-8">
              <StatCard
                icon={<Users className="w-6 h-6" />}
                label="Total Referrals"
                value={referralData.stats.total_referrals}
              />
              <StatCard
                icon={<TrendingUp className="w-6 h-6" />}
                label="Conversions"
                value={referralData.stats.converted_referrals}
              />
              <StatCard
                icon={<Gift className="w-6 h-6" />}
                label="Pending"
                value={referralData.stats.pending_referrals}
              />
              <StatCard
                icon={<DollarSign className="w-6 h-6" />}
                label="Total Earned"
                value={`$${referralData.stats.total_rewards.toFixed(2)}`}
              />
            </div>
          )}
        </div>
      </div>

      <div className="container-custom py-8 space-y-8">
        {/* Referral Code Section */}
        {referralData && (
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow-lg p-8">
            <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
              Your Referral Code
            </h2>
            
            <div className="bg-gradient-to-r from-blue-50 to-purple-50 dark:from-blue-900/20 dark:to-purple-900/20 rounded-lg p-6 mb-6">
              <p className="text-sm text-gray-600 dark:text-gray-400 mb-2">Your unique code:</p>
              <div className="flex items-center gap-4 mb-4">
                <span className="text-4xl font-bold font-mono text-blue-600 dark:text-blue-400">
                  {referralData.referral_code}
                </span>
                <button
                  onClick={handleCopyCode}
                  className="flex items-center gap-2 px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 transition-colors"
                >
                  {copied ? (
                    <>
                      <Check className="w-5 h-5" />
                      Copied!
                    </>
                  ) : (
                    <>
                      <Copy className="w-5 h-5" />
                      Copy Link
                    </>
                  )}
                </button>
                <button
                  onClick={handleShare}
                  className="flex items-center gap-2 px-4 py-2 border border-blue-500 text-blue-500 rounded-lg hover:bg-blue-50 dark:hover:bg-blue-900/20 transition-colors"
                >
                  <Share2 className="w-5 h-5" />
                  Share
                </button>
              </div>
              
              <div className="bg-white dark:bg-gray-800 rounded p-3">
                <p className="text-xs text-gray-500 dark:text-gray-400 mb-1">Referral URL:</p>
                <code className="text-sm text-gray-900 dark:text-white break-all">
                  {referralData.referral_url}
                </code>
              </div>
            </div>

            {/* Share Options */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <ShareButton
                icon={<Mail className="w-5 h-5" />}
                label="Email"
                onClick={() => window.location.href = `mailto:?subject=Join CoachConnect&body=${referralData.referral_url}`}
              />
              <ShareButton
                icon={<MessageCircle className="w-5 h-5" />}
                label="SMS"
                onClick={() => window.location.href = `sms:?body=Join CoachConnect with my code ${referralData.referral_code}: ${referralData.referral_url}`}
              />
              <ShareButton
                icon={<Facebook className="w-5 h-5" />}
                label="Facebook"
                onClick={() => window.open(`https://www.facebook.com/sharer/sharer.php?u=${encodeURIComponent(referralData.referral_url)}`)}
              />
              <ShareButton
                icon={<Twitter className="w-5 h-5" />}
                label="Twitter"
                onClick={() => window.open(`https://twitter.com/intent/tweet?text=Join CoachConnect with my referral code!&url=${encodeURIComponent(referralData.referral_url)}`)}
              />
            </div>
          </div>
        )}

        {/* How It Works */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-8">
          <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
            How It Works
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <Step
              number="1"
              title="Share Your Code"
              description="Share your unique referral code with friends via email, social media, or messaging."
            />
            <Step
              number="2"
              title="Friends Sign Up"
              description="Your friends create an account using your code and get $10 off their first booking."
            />
            <Step
              number="3"
              title="Earn Rewards"
              description="When they complete their first booking, you both get $10 in credits!"
            />
          </div>
        </div>

        {/* Rewards Summary */}
        {rewards && (
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-8">
            <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
              Your Rewards
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-6">
              <div className="text-center p-4 bg-green-50 dark:bg-green-900/20 rounded-lg">
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Total Earned</p>
                <p className="text-3xl font-bold text-green-600 dark:text-green-400">
                  ${rewards.summary.total_earned.toFixed(2)}
                </p>
              </div>
              <div className="text-center p-4 bg-blue-50 dark:bg-blue-900/20 rounded-lg">
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Available</p>
                <p className="text-3xl font-bold text-blue-600 dark:text-blue-400">
                  ${rewards.summary.available.toFixed(2)}
                </p>
              </div>
              <div className="text-center p-4 bg-gray-50 dark:bg-gray-700 rounded-lg">
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Used</p>
                <p className="text-3xl font-bold text-gray-600 dark:text-gray-400">
                  ${rewards.summary.total_used.toFixed(2)}
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Referral History */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-8">
          <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
            Referral History
          </h2>
          
          {referrals.length === 0 ? (
            <div className="text-center py-12">
              <Users className="w-16 h-16 mx-auto mb-4 text-gray-300" />
              <p className="text-gray-600 dark:text-gray-400 mb-2">No referrals yet</p>
              <p className="text-sm text-gray-500 dark:text-gray-500">
                Start sharing your code to earn rewards!
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {referrals.map(referral => (
                <ReferralCard key={referral.id} referral={referral} />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

// Stat Card Component
const StatCard = ({ icon, label, value }) => (
  <div className="bg-white bg-opacity-20 backdrop-blur rounded-lg p-4">
    <div className="flex items-center gap-3 mb-2">
      {icon}
      <span className="text-sm text-blue-100">{label}</span>
    </div>
    <p className="text-3xl font-bold">{value}</p>
  </div>
);

// Share Button Component
const ShareButton = ({ icon, label, onClick }) => (
  <button
    onClick={onClick}
    className="flex items-center justify-center gap-2 p-3 border border-gray-300 dark:border-gray-600 rounded-lg hover:bg-gray-50 dark:hover:bg-gray-700 transition-colors"
  >
    {icon}
    <span className="text-sm text-gray-700 dark:text-gray-300">{label}</span>
  </button>
);

// Step Component
const Step = ({ number, title, description }) => (
  <div className="text-center">
    <div className="w-12 h-12 bg-blue-500 text-white rounded-full flex items-center justify-center text-xl font-bold mx-auto mb-4">
      {number}
    </div>
    <h3 className="font-semibold text-gray-900 dark:text-white mb-2">{title}</h3>
    <p className="text-sm text-gray-600 dark:text-gray-400">{description}</p>
  </div>
);

// Referral Card Component
const ReferralCard = ({ referral }) => {
  const statusColors = {
    'pending': 'bg-yellow-100 dark:bg-yellow-900/20 text-yellow-800 dark:text-yellow-400',
    'signed_up': 'bg-blue-100 dark:bg-blue-900/20 text-blue-800 dark:text-blue-400',
    'converted': 'bg-green-100 dark:bg-green-900/20 text-green-800 dark:text-green-400'
  };

  return (
    <div className="flex items-center justify-between p-4 border border-gray-200 dark:border-gray-700 rounded-lg hover:bg-gray-50 dark:hover:bg-gray-700/50 transition-colors">
      <div className="flex-1">
        <p className="font-medium text-gray-900 dark:text-white">
          {referral.referee_name || referral.referee_email}
        </p>
        <p className="text-sm text-gray-500 dark:text-gray-400">
          Joined {new Date(referral.created_at).toLocaleDateString()}
        </p>
      </div>
      <div className="text-right">
        <span className={`px-3 py-1 rounded-full text-xs font-medium ${statusColors[referral.status]}`}>
          {referral.status === 'converted' ? 'Earned $10' : referral.status}
        </span>
        {referral.converted_at && (
          <p className="text-xs text-gray-500 dark:text-gray-400 mt-1">
            Converted {new Date(referral.converted_at).toLocaleDateString()}
          </p>
        )}
      </div>
    </div>
  );
};

export default ReferralProgramPage;
