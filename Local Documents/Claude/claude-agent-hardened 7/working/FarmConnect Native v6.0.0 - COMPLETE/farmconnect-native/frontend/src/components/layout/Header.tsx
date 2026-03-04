'use client';

import { ShoppingCart, Search, Bell, User, Menu, LogOut } from 'lucide-react';
import Link from 'next/link';
import { useAuthStore, useCartStore, useUIStore } from '@/lib/store';
import { useRouter } from 'next/navigation';

export default function Header() {
  const { user, isAuthenticated, logout } = useAuthStore();
  const { getItemCount } = useCartStore();
  const { toggleCart } = useUIStore();
  const router = useRouter();

  const itemCount = getItemCount();

  const handleLogout = () => {
    logout();
    router.push('/login');
  };

  return (
    <header className="bg-white border-b border-gray-200 sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4">
        <div className="flex items-center justify-between">
          {/* Logo */}
          <Link href="/" className="flex items-center gap-2">
            <h1 className="text-2xl font-bold gradient-green bg-clip-text text-transparent">
              🌾 FarmConnect
            </h1>
          </Link>

          {/* Desktop Navigation */}
          <nav className="hidden lg:flex items-center gap-6">
            <Link href="/" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">
              Home
            </Link>
            <Link href="/products" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">
              Products
            </Link>
            {isAuthenticated && user?.role === 'FARMER' && (
              <>
                <Link href="/dashboard" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">
                  Dashboard
                </Link>
                <Link href="/fintech" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">
                  Finance
                </Link>
              </>
            )}
            {isAuthenticated && user?.role === 'CUSTOMER' && (
              <Link href="/orders" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">
                Orders
              </Link>
            )}
          </nav>

          {/* Actions */}
          <div className="flex items-center gap-4">
            {/* Search - Desktop */}
            <div className="hidden lg:block relative w-80">
              <input
                type="text"
                placeholder="Search products..."
                className="w-full px-4 py-2 pl-10 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-green-500"
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    const value = (e.target as HTMLInputElement).value;
                    if (value) {
                      router.push(`/products?search=${encodeURIComponent(value)}`);
                    }
                  }
                }}
              />
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
            </div>

            {/* Notifications */}
            {isAuthenticated && (
              <button className="p-2 hover:bg-gray-100 rounded-lg relative hidden lg:block">
                <Bell className="w-5 h-5 text-gray-700" />
                <span className="absolute top-1 right-1 w-2 h-2 bg-green-500 rounded-full"></span>
              </button>
            )}

            {/* Cart */}
            <button 
              onClick={toggleCart}
              className="p-2 hover:bg-gray-100 rounded-lg relative"
            >
              <ShoppingCart className="w-5 h-5 text-gray-700" />
              {itemCount > 0 && (
                <span className="absolute -top-1 -right-1 bg-green-600 text-white text-xs font-bold rounded-full w-5 h-5 flex items-center justify-center">
                  {itemCount}
                </span>
              )}
            </button>

            {/* User Menu */}
            {isAuthenticated ? (
              <div className="relative group">
                <button className="p-2 hover:bg-gray-100 rounded-lg flex items-center gap-2">
                  <User className="w-5 h-5 text-gray-700" />
                  <span className="hidden lg:inline text-sm font-medium text-gray-700">
                    {user?.firstName}
                  </span>
                </button>
                <div className="absolute right-0 mt-2 w-48 bg-white rounded-lg shadow-lg border border-gray-200 opacity-0 invisible group-hover:opacity-100 group-hover:visible transition-all">
                  <Link
                    href="/profile"
                    className="block px-4 py-2 text-sm text-gray-700 hover:bg-gray-50"
                  >
                    Profile Settings
                  </Link>
                  <Link
                    href="/orders"
                    className="block px-4 py-2 text-sm text-gray-700 hover:bg-gray-50"
                  >
                    My Orders
                  </Link>
                  <button
                    onClick={handleLogout}
                    className="w-full text-left px-4 py-2 text-sm text-red-600 hover:bg-gray-50 flex items-center gap-2"
                  >
                    <LogOut className="w-4 h-4" />
                    Logout
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex items-center gap-2">
                <Link
                  href="/login"
                  className="px-4 py-2 text-sm font-medium text-gray-700 hover:text-green-600"
                >
                  Login
                </Link>
                <Link
                  href="/register"
                  className="px-4 py-2 text-sm font-medium bg-green-600 text-white rounded-lg hover:bg-green-700"
                >
                  Sign Up
                </Link>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
