'use client';

import { useState, useEffect } from 'react';
import { CreditCard, TrendingUp, Shield, DollarSign } from 'lucide-react';
import { api } from '@/lib/api';
import { useAuthStore } from '@/lib/store';
import { useRouter } from 'next/navigation';

export default function FintechPage() {
  const router = useRouter();
  const { isAuthenticated, user } = useAuthStore();
  const [creditProfile, setCreditProfile] = useState<any>(null);
  const [loans, setLoans] = useState<any[]>([]);
  const [policies, setPolicies] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push('/login?redirect=/fintech');
      return;
    }
    if (user?.role !== 'FARMER') {
      alert('Financial services are only available for farmers');
      router.push('/');
      return;
    }
    fetchFintechData();
  }, [isAuthenticated, user]);

  const fetchFintechData = async () => {
    try {
      setLoading(true);
      
      // Fetch credit profile
      try {
        const profileRes = await api.fintech.getCreditProfile();
        setCreditProfile(profileRes.data.data.creditProfile);
      } catch (error) {
        console.log('No credit profile yet');
      }

      // Fetch loans
      try {
        const loansRes = await api.fintech.getLoans();
        setLoans(loansRes.data.data.loans);
      } catch (error) {
        console.log('Error fetching loans');
      }

      // Fetch insurance policies
      try {
        const policiesRes = await api.fintech.getPolicies();
        setPolicies(policiesRes.data.data.policies);
      } catch (error) {
        console.log('Error fetching policies');
      }
    } catch (error) {
      console.error('Error fetching fintech data:', error);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-green-600 border-t-transparent"></div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 py-12">
      <div className="max-w-7xl mx-auto px-4 sm:px-6">
        <h1 className="text-3xl font-bold text-gray-900 mb-8">Agricultural Finance</h1>

        {/* Credit Score Card */}
        <div className="grid md:grid-cols-3 gap-6 mb-8">
          <div className="bg-gradient-to-br from-green-600 to-emerald-600 text-white rounded-2xl p-6 shadow-lg">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold">Credit Score</h3>
              <CreditCard className="w-6 h-6" />
            </div>
            <div className="text-4xl font-bold mb-2">
              {creditProfile ? creditProfile.creditScore : '---'}
            </div>
            <p className="text-green-100 text-sm">
              {creditProfile ? `${creditProfile.riskCategory} Risk` : 'Get assessed'}
            </p>
          </div>

          <div className="bg-white rounded-2xl p-6 shadow-lg">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-gray-900">Active Loans</h3>
              <DollarSign className="w-6 h-6 text-green-600" />
            </div>
            <div className="text-4xl font-bold text-gray-900 mb-2">
              {loans.filter(l => l.status === 'ACTIVE').length}
            </div>
            <p className="text-gray-500 text-sm">Total borrowed</p>
          </div>

          <div className="bg-white rounded-2xl p-6 shadow-lg">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-gray-900">Insurance</h3>
              <Shield className="w-6 h-6 text-green-600" />
            </div>
            <div className="text-4xl font-bold text-gray-900 mb-2">
              {policies.filter(p => p.status === 'ACTIVE').length}
            </div>
            <p className="text-gray-500 text-sm">Active policies</p>
          </div>
        </div>

        {/* Quick Actions */}
        <div className="grid md:grid-cols-2 gap-6 mb-8">
          <div className="bg-white rounded-2xl p-8 shadow-lg text-center">
            <TrendingUp className="w-12 h-12 text-green-600 mx-auto mb-4" />
            <h3 className="text-xl font-bold text-gray-900 mb-2">Apply for Micro-Loan</h3>
            <p className="text-gray-600 mb-6">
              Get funding for seeds, equipment, or operations. $500 - $50,000.
            </p>
            <button className="px-6 py-3 bg-green-600 text-white rounded-lg hover:bg-green-700 font-semibold">
              Apply Now
            </button>
          </div>

          <div className="bg-white rounded-2xl p-8 shadow-lg text-center">
            <Shield className="w-12 h-12 text-green-600 mx-auto mb-4" />
            <h3 className="text-xl font-bold text-gray-900 mb-2">Parametric Insurance</h3>
            <p className="text-gray-600 mb-6">
              Protect your crops with automatic payouts based on satellite data.
            </p>
            <button className="px-6 py-3 bg-green-600 text-white rounded-lg hover:bg-green-700 font-semibold">
              Get Quote
            </button>
          </div>
        </div>

        {/* Features */}
        <div className="bg-white rounded-2xl p-8 shadow-lg">
          <h2 className="text-2xl font-bold text-gray-900 mb-6">How It Works</h2>
          <div className="grid md:grid-cols-3 gap-8">
            <div>
              <div className="w-12 h-12 bg-green-100 rounded-full flex items-center justify-center mb-4">
                <span className="text-2xl">1️⃣</span>
              </div>
              <h3 className="font-bold text-lg mb-2">AI Credit Scoring</h3>
              <p className="text-gray-600 text-sm">
                No credit history needed. We use satellite data, yields, and farm performance.
              </p>
            </div>

            <div>
              <div className="w-12 h-12 bg-green-100 rounded-full flex items-center justify-center mb-4">
                <span className="text-2xl">2️⃣</span>
              </div>
              <h3 className="font-bold text-lg mb-2">Instant Approval</h3>
              <p className="text-gray-600 text-sm">
                Get approved in minutes. Funds in your account within 24-48 hours.
              </p>
            </div>

            <div>
              <div className="w-12 h-12 bg-green-100 rounded-full flex items-center justify-center mb-4">
                <span className="text-2xl">3️⃣</span>
              </div>
              <h3 className="font-bold text-lg mb-2">Auto Payouts</h3>
              <p className="text-gray-600 text-sm">
                Insurance claims processed automatically when triggers are met.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
