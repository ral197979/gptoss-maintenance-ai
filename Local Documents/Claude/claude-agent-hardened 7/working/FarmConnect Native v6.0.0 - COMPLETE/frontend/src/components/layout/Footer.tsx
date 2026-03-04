'use client';

import Link from 'next/link';

export default function Footer() {
  return (
    <footer className="bg-white border-t border-gray-200 mt-auto">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
          <div>
            <h3 className="text-sm font-semibold text-gray-900 mb-3">FarmConnect</h3>
            <p className="text-xs text-gray-500 leading-relaxed">
              Connecting local farmers with buyers. Fresh produce, direct from the farm.
            </p>
          </div>
          <div>
            <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-3">Shop</h3>
            <ul className="space-y-2">
              <li><Link href="/products" className="text-sm text-gray-600 hover:text-blue-600">Products</Link></li>
              <li><Link href="/orders" className="text-sm text-gray-600 hover:text-blue-600">My Orders</Link></li>
            </ul>
          </div>
          <div>
            <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-3">Farmers</h3>
            <ul className="space-y-2">
              <li><Link href="/harvest" className="text-sm text-gray-600 hover:text-blue-600">Harvest Forecast</Link></li>
              <li><Link href="/fintech" className="text-sm text-gray-600 hover:text-blue-600">Finance</Link></li>
            </ul>
          </div>
          <div>
            <h3 className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-3">Account</h3>
            <ul className="space-y-2">
              <li><Link href="/login" className="text-sm text-gray-600 hover:text-blue-600">Sign In</Link></li>
              <li><Link href="/register" className="text-sm text-gray-600 hover:text-blue-600">Create Account</Link></li>
            </ul>
          </div>
        </div>
        <div className="mt-8 pt-6 border-t border-gray-100">
          <p className="text-xs text-gray-400 text-center">
            &copy; {new Date().getFullYear()} FarmConnect. All rights reserved.
          </p>
        </div>
      </div>
    </footer>
  );
}
