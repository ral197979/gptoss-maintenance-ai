'use client';

import { useState, useEffect } from 'react';
import { CreditCard, TrendingUp, Shield, DollarSign } from 'lucide-react';
import { api } from '@/lib/api';
import { useAuthStore } from '@/lib/store';
import { useRouter } from 'next/navigation';

interface CreditProfile {
  creditScore: number;
  riskCategory: string;
}

interface Loan {
  id: string;
  status: string;
  amount: number;
}

interface Policy {
  id: string;
  status: string;
  coverage: number;
}

export default function FintechPage() {
  const router = useRouter();
  const { isAuthenticated, user } = useAuthStore();
  const [creditProfile, setCreditProfile] = useState<CreditProfile | null>(null);
  const [loans, setLoans] = useState<Loan[]>([]);
  const [policies, setPolicies] = useState<Policy[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!isAuthenticated) {
      router.push('/login?redirect=/fintech');
      return;
    }
    if (user?.role !== 'FARMER') {
      router.push('/');
      return;
    }
    fetchFintechData();
  }, [isAuthenticated, user, router]);

  const fetchFintechData = async () => {
    try {
      setLoading(true);

      try {
        const profileRes = await api.fintech.getCreditProfile();
        setCreditProfile(profileRes.data.data.creditProfile);
      } catch {
        // No credit profile available yet
      }

      try {
        const loansRes = await api.fintech.getLoans();
        setLoans(loansRes.data.data.loans);
      } catch {
        // No loans available
      }

      try {
        const policiesRes = await api.fintech.getPolicies();
        setPolicies(policiesRes.data.data.policies);
      } catch {
        // No policies available
      }
    } catch {
      setError('Failed to load financial data. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center" role="status" aria-label="Loading">
        <div className="animate-spin rounded-full h-8 w-8 border-2 border-blue-600 border-t-transparent"></div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6">
        <h1 className="text-2xl font-bold text-gray-900 mb-6">Agricultural Finance</h1>

        {error && (
          <div role="alert" className="mb-4 p-3 bg-red-50 border border-red-200 rounded-md text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="grid md:grid-cols-3 gap-4 mb-8">
          <div className="bg-blue-600 text-white rounded-lg p-5">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-medium text-sm">Credit Score</h3>
              <CreditCard className="w-5 h-5 opacity-80" />
            </div>
            <div className="text-3xl font-bold mb-1">
              {creditProfile ? creditProfile.creditScore : '---'}
            </div>
            <p className="text-blue-200 text-sm">
              {creditProfile ? `${creditProfile.riskCategory} Risk` : 'Get assessed'}
            </p>
          </div>

          <div className="bg-white rounded-lg p-5 border border-gray-200">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-medium text-sm text-gray-700">Active Loans</h3>
              <DollarSign className="w-5 h-5 text-gray-400" />
            </div>
            <div className="text-3xl font-bold text-gray-900 mb-1">
              {loans.filter(l => l.status === 'ACTIVE').length}
            </div>
            <p className="text-gray-500 text-sm">Total borrowed</p>
          </div>

          <div className="bg-white rounded-lg p-5 border border-gray-200">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-medium text-sm text-gray-700">Insurance</h3>
              <Shield className="w-5 h-5 text-gray-400" />
            </div>
            <div className="text-3xl font-bold text-gray-900 mb-1">
              {policies.filter(p => p.status === 'ACTIVE').length}
            </div>
            <p className="text-gray-500 text-sm">Active policies</p>
          </div>
        </div>

        <div className="grid md:grid-cols-2 gap-4 mb-8">
          <div className="bg-white rounded-lg p-6 border border-gray-200">
            <TrendingUp className="w-8 h-8 text-blue-600 mb-4" />
            <h3 className="text-lg font-semibold text-gray-900 mb-2">Apply for Micro-Loan</h3>
            <p className="text-gray-500 text-sm mb-5">
              Get funding for seeds, equipment, or operations. $500 - $50,000.
            </p>
            <button className="px-5 py-2.5 bg-blue-600 text-white rounded-md hover:bg-blue-700 font-medium text-sm">
              Apply Now
            </button>
          </div>

          <div className="bg-white rounded-lg p-6 border border-gray-200">
            <Shield className="w-8 h-8 text-blue-600 mb-4" />
            <h3 className="text-lg font-semibold text-gray-900 mb-2">Parametric Insurance</h3>
            <p className="text-gray-500 text-sm mb-5">
              Protect your crops with automatic payouts based on satellite data.
            </p>
            <button className="px-5 py-2.5 bg-blue-600 text-white rounded-md hover:bg-blue-700 font-medium text-sm">
              Get Quote
            </button>
          </div>
        </div>

        <div className="bg-white rounded-lg p-6 border border-gray-200">
          <h2 className="text-lg font-semibold text-gray-900 mb-5">How It Works</h2>
          <div className="grid md:grid-cols-3 gap-6">
            <div>
              <div className="w-8 h-8 bg-blue-100 rounded-md flex items-center justify-center mb-3">
                <span className="text-sm font-bold text-blue-600">1</span>
              </div>
              <h3 className="font-semibold text-sm mb-1">AI Credit Scoring</h3>
              <p className="text-gray-500 text-sm">
                No credit history needed. We use satellite data, yields, and farm performance.
              </p>
            </div>

            <div>
              <div className="w-8 h-8 bg-blue-100 rounded-md flex items-center justify-center mb-3">
                <span className="text-sm font-bold text-blue-600">2</span>
              </div>
              <h3 className="font-semibold text-sm mb-1">Instant Approval</h3>
              <p className="text-gray-500 text-sm">
                Get approved in minutes. Funds in your account within 24-48 hours.
              </p>
            </div>

            <div>
              <div className="w-8 h-8 bg-blue-100 rounded-md flex items-center justify-center mb-3">
                <span className="text-sm font-bold text-blue-600">3</span>
              </div>
              <h3 className="font-semibold text-sm mb-1">Auto Payouts</h3>
              <p className="text-gray-500 text-sm">
                Insurance claims processed automatically when triggers are met.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
