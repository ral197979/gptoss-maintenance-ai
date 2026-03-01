/**
 * ReferralDashboard Component - CoachConnect v5.7.0
 * Display referral code, share options, stats, and reward history
 */

import React, { useState, useEffect } from 'react';
import { IoCopyOutline, IoShareSocialOutline, IoMailOutline, IoChatbubbleOutline, IoCheckmarkCircle, IoGiftOutline, IoTrophyOutline } from 'react-icons/io5';
import { FaQrcode } from 'react-icons/fa';
import QRCode from 'qrcode.react';
import { referralSystem } from '../../utils/referralSystem';
import { useAuth } from '../../contexts/AuthContext';

const ReferralDashboard = () => {
  const { user } = useAuth();
  const [referralCode, setReferralCode] = useState(null);
  const [stats, setStats] = useState(null);
  const [referrals, setReferrals] = useState([]);
  const [rewards, setRewards] = useState([]);
  const [loading, setLoading] = useState(true);
  const [copied, setCopied] = useState(false);
  const [showQR, setShowQR] = useState(false);

  useEffect(() => {
    loadReferralData();
  }, []);

  const loadReferralData = async () => {
    try {
      // Get or create referral code
      let code = await referralSystem.getReferralCode();
      
      if (!code) {
        code = await referralSystem.initializeReferralCode(user.id, user.username || user.name);
      }

      setReferralCode(code);

      // Load stats, referrals, and rewards in parallel
      const [statsData, referralsData, rewardsData] = await Promise.all([
        referralSystem.getReferralStats(),
        referralSystem.getReferrals(),
        referralSystem.getRewards()
      ]);

      setStats(statsData);
      setReferrals(referralsData);
      setRewards(rewardsData);
    } catch (error) {
      console.error('Error loading referral data:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleCopyCode = async () => {
    const result = await referralSystem.copyToClipboard(referralCode);
    
    if (result.success) {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleShareEmail = () => {
    referralSystem.shareViaEmail(referralCode);
  };

  const handleShareSMS = () => {
    referralSystem.shareViaSMS(referralCode);
  };

  const handleRedeemReward = async (rewardId) => {
    const result = await referralSystem.redeemReward(rewardId);
    
    if (result.success) {
      alert('Reward redeemed successfully!');
      loadReferralData(); // Refresh data
    } else {
      alert(`Failed to redeem reward: ${result.error}`);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center p-12">
        <div className="text-gray-600 dark:text-gray-400">Loading referral dashboard...</div>
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="bg-gradient-to-r from-indigo-600 to-purple-600 rounded-lg shadow-lg p-8 text-white">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-3xl font-bold mb-2">Refer Friends, Earn Rewards!</h2>
            <p className="text-indigo-100">Share CoachConnect and get rewarded when your friends sign up</p>
          </div>
          <IoGiftOutline className="w-16 h-16 opacity-50" />
        </div>
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Total Referrals</p>
          <p className="text-3xl font-bold text-gray-900 dark:text-white">{stats?.total_referrals || 0}</p>
        </div>
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Active Referrals</p>
          <p className="text-3xl font-bold text-green-600">{stats?.active_referrals || 0}</p>
        </div>
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Total Earned</p>
          <p className="text-3xl font-bold text-gray-900 dark:text-white">
            {referralSystem.formatReward(stats?.total_earned || 0)}
          </p>
        </div>
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Pending Rewards</p>
          <p className="text-3xl font-bold text-indigo-600">
            {referralSystem.formatReward(stats?.pending_rewards || 0)}
          </p>
        </div>
      </div>

      {/* Referral Code Card */}
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">Your Referral Code</h3>
        
        <div className="bg-gray-50 dark:bg-gray-900 rounded-lg p-6 mb-4">
          <div className="text-center mb-4">
            <p className="text-5xl font-bold text-indigo-600 tracking-wider">{referralCode}</p>
          </div>
          
          <div className="flex items-center justify-center gap-3">
            <button
              onClick={handleCopyCode}
              className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-700 text-white px-6 py-3 rounded-lg transition-colors"
            >
              {copied ? (
                <>
                  <IoCheckmarkCircle className="w-5 h-5" />
                  Copied!
                </>
              ) : (
                <>
                  <IoCopyOutline className="w-5 h-5" />
                  Copy Link
                </>
              )}
            </button>
            
            <button
              onClick={() => setShowQR(!showQR)}
              className="flex items-center gap-2 bg-gray-600 hover:bg-gray-700 text-white px-6 py-3 rounded-lg transition-colors"
            >
              <FaQrcode className="w-5 h-5" />
              QR Code
            </button>
          </div>
        </div>

        {showQR && (
          <div className="bg-white dark:bg-gray-700 rounded-lg p-6 flex justify-center mb-4">
            <QRCode 
              value={referralSystem.getShareUrl(referralCode)} 
              size={200}
              level="H"
            />
          </div>
        )}

        {/* Share Options */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <button
            onClick={handleShareEmail}
            className="flex items-center justify-center gap-2 bg-blue-600 hover:bg-blue-700 text-white px-4 py-3 rounded-lg transition-colors"
          >
            <IoMailOutline className="w-5 h-5" />
            Share via Email
          </button>
          
          <button
            onClick={handleShareSMS}
            className="flex items-center justify-center gap-2 bg-green-600 hover:bg-green-700 text-white px-4 py-3 rounded-lg transition-colors"
          >
            <IoChatbubbleOutline className="w-5 h-5" />
            Share via SMS
          </button>
          
          <button
            onClick={handleCopyCode}
            className="flex items-center justify-center gap-2 bg-purple-600 hover:bg-purple-700 text-white px-4 py-3 rounded-lg transition-colors"
          >
            <IoShareSocialOutline className="w-5 h-5" />
            Share on Social
          </button>
        </div>
      </div>

      {/* How It Works */}
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
        <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">How It Works</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="text-center">
            <div className="w-12 h-12 bg-indigo-100 dark:bg-indigo-900/20 rounded-full flex items-center justify-center mx-auto mb-3">
              <span className="text-2xl font-bold text-indigo-600">1</span>
            </div>
            <h4 className="font-semibold text-gray-900 dark:text-white mb-2">Share Your Code</h4>
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Share your unique referral code with friends and family
            </p>
          </div>
          
          <div className="text-center">
            <div className="w-12 h-12 bg-indigo-100 dark:bg-indigo-900/20 rounded-full flex items-center justify-center mx-auto mb-3">
              <span className="text-2xl font-bold text-indigo-600">2</span>
            </div>
            <h4 className="font-semibold text-gray-900 dark:text-white mb-2">They Sign Up</h4>
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Your friends register using your referral code
            </p>
          </div>
          
          <div className="text-center">
            <div className="w-12 h-12 bg-indigo-100 dark:bg-indigo-900/20 rounded-full flex items-center justify-center mx-auto mb-3">
              <span className="text-2xl font-bold text-indigo-600">3</span>
            </div>
            <h4 className="font-semibold text-gray-900 dark:text-white mb-2">Earn Rewards</h4>
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Get $5 per signup + $10 when they book + 5% commission
            </p>
          </div>
        </div>
      </div>

      {/* Recent Referrals */}
      {referrals.length > 0 && (
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">Recent Referrals</h3>
          <div className="space-y-3">
            {referrals.slice(0, 10).map((referral, index) => (
              <div
                key={index}
                className="flex items-center justify-between py-3 border-b border-gray-100 dark:border-gray-700 last:border-0"
              >
                <div>
                  <p className="font-medium text-gray-900 dark:text-white">
                    {referral.referred_user_name || 'New User'}
                  </p>
                  <p className="text-sm text-gray-500 dark:text-gray-400">
                    Joined {new Date(referral.created_at).toLocaleDateString()}
                  </p>
                </div>
                <div className="text-right">
                  <p className="font-semibold text-green-600">
                    +{referralSystem.formatReward(referralSystem.calculateReward(referral))}
                  </p>
                  <span
                    className={`text-xs px-2 py-1 rounded-full ${
                      referral.status === 'completed'
                        ? 'bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-300'
                        : 'bg-yellow-100 text-yellow-800 dark:bg-yellow-900/20 dark:text-yellow-300'
                    }`}
                  >
                    {referral.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Available Rewards */}
      {rewards.length > 0 && (
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">Available Rewards</h3>
          <div className="space-y-3">
            {rewards.map((reward) => (
              <div
                key={reward.id}
                className="flex items-center justify-between p-4 bg-green-50 dark:bg-green-900/10 border border-green-200 dark:border-green-800 rounded-lg"
              >
                <div className="flex items-center gap-4">
                  <IoTrophyOutline className="w-8 h-8 text-green-600" />
                  <div>
                    <p className="font-semibold text-gray-900 dark:text-white">
                      {referralSystem.formatReward(reward.amount)}
                    </p>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      {reward.description || 'Referral reward'}
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => handleRedeemReward(reward.id)}
                  className="bg-green-600 hover:bg-green-700 text-white px-4 py-2 rounded-lg transition-colors"
                >
                  Redeem
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default ReferralDashboard;
