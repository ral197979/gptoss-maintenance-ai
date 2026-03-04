'use client';

import { useState } from 'react';
import { ShoppingCart, Search, Bell, User, LogOut, Menu, X } from 'lucide-react';
import Link from 'next/link';
import { useAuthStore, useCartStore, useUIStore } from '@/lib/store';
import { useRouter } from 'next/navigation';

export default function Header() {
  const { user, isAuthenticated, logout } = useAuthStore();
  const { getItemCount } = useCartStore();
  const { toggleCart } = useUIStore();
  const router = useRouter();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const itemCount = getItemCount();

  const handleLogout = () => {
    logout();
    setMobileMenuOpen(false);
    router.push('/login');
  };

  const closeMobile = () => setMobileMenuOpen(false);

  return (
    <header className="bg-white border-b border-gray-200 sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3">
        <div className="flex items-center justify-between">
          <Link href="/" className="flex items-center gap-2">
            <h1 className="text-xl font-bold text-gray-900">
              FarmConnect
            </h1>
          </Link>

          <nav className="hidden lg:flex items-center gap-6">
            <Link href="/" className="text-sm font-medium text-gray-600 hover:text-blue-600 transition-colors">
              Home
            </Link>
            <Link href="/products" className="text-sm font-medium text-gray-600 hover:text-blue-600 transition-colors">
              Products
            </Link>
            {isAuthenticated && user?.role === 'FARMER' && (
              <>
                <Link href="/dashboard" className="text-sm font-medium text-gray-600 hover:text-blue-600 transition-colors">
                  Dashboard
                </Link>
                <Link href="/fintech" className="text-sm font-medium text-gray-600 hover:text-blue-600 transition-colors">
                  Finance
                </Link>
              </>
            )}
            {isAuthenticated && user?.role === 'CUSTOMER' && (
              <Link href="/orders" className="text-sm font-medium text-gray-600 hover:text-blue-600 transition-colors">
                Orders
              </Link>
            )}
          </nav>

          <div className="flex items-center gap-3">
            <div className="hidden lg:block relative w-72">
              <input
                type="text"
                aria-label="Search products"
                placeholder="Search products..."
                className="w-full px-4 py-2 pl-10 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-100 focus:border-blue-500 text-sm"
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

            {isAuthenticated && (
              <button aria-label="Notifications" className="p-2 hover:bg-gray-100 rounded-md relative hidden lg:block">
                <Bell className="w-5 h-5 text-gray-600" />
                <span className="absolute top-1 right-1 w-2 h-2 bg-blue-500 rounded-full"></span>
              </button>
            )}

            <button
              aria-label="Shopping cart"
              onClick={toggleCart}
              className="p-2 hover:bg-gray-100 rounded-md relative"
            >
              <ShoppingCart className="w-5 h-5 text-gray-600" />
              {itemCount > 0 && (
                <span className="absolute -top-1 -right-1 bg-blue-600 text-white text-xs font-semibold rounded-full w-5 h-5 flex items-center justify-center">
                  {itemCount}
                </span>
              )}
            </button>

            {isAuthenticated ? (
              <div className="relative group hidden lg:block">
                <button aria-label="Account menu" aria-haspopup="true" className="p-2 hover:bg-gray-100 rounded-md flex items-center gap-2">
                  <User className="w-5 h-5 text-gray-600" />
                  <span className="text-sm font-medium text-gray-700">
                    {user?.firstName}
                  </span>
                </button>
                <div className="absolute right-0 mt-1 w-48 bg-white rounded-md shadow-lg border border-gray-200 opacity-0 invisible group-hover:opacity-100 group-hover:visible group-focus-within:opacity-100 group-focus-within:visible transition-all">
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
              <div className="hidden lg:flex items-center gap-2">
                <Link
                  href="/login"
                  className="px-4 py-2 text-sm font-medium text-gray-700 hover:text-blue-600"
                >
                  Login
                </Link>
                <Link
                  href="/register"
                  className="px-4 py-2 text-sm font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700"
                >
                  Sign Up
                </Link>
              </div>
            )}

            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="p-2 hover:bg-gray-100 rounded-md lg:hidden"
              aria-label={mobileMenuOpen ? 'Close menu' : 'Open menu'}
            >
              {mobileMenuOpen ? (
                <X className="w-5 h-5 text-gray-600" />
              ) : (
                <Menu className="w-5 h-5 text-gray-600" />
              )}
            </button>
          </div>
        </div>
      </div>

      {mobileMenuOpen && (
        <div className="lg:hidden border-t border-gray-200 bg-white">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 space-y-3">
            <div className="relative">
              <input
                type="text"
                aria-label="Search products"
                placeholder="Search products..."
                className="w-full px-4 py-2 pl-10 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-100 focus:border-blue-500 text-sm"
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    const value = (e.target as HTMLInputElement).value;
                    if (value) {
                      router.push(`/products?search=${encodeURIComponent(value)}`);
                      closeMobile();
                    }
                  }
                }}
              />
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
            </div>

            <nav className="flex flex-col divide-y divide-gray-100">
              <Link href="/" onClick={closeMobile} className="py-2.5 text-sm font-medium text-gray-700 hover:text-blue-600">
                Home
              </Link>
              <Link href="/products" onClick={closeMobile} className="py-2.5 text-sm font-medium text-gray-700 hover:text-blue-600">
                Products
              </Link>
              {isAuthenticated && user?.role === 'FARMER' && (
                <>
                  <Link href="/dashboard" onClick={closeMobile} className="py-2.5 text-sm font-medium text-gray-700 hover:text-blue-600">
                    Dashboard
                  </Link>
                  <Link href="/fintech" onClick={closeMobile} className="py-2.5 text-sm font-medium text-gray-700 hover:text-blue-600">
                    Finance
                  </Link>
                  <Link href="/harvest" onClick={closeMobile} className="py-2.5 text-sm font-medium text-gray-700 hover:text-blue-600">
                    Harvest
                  </Link>
                </>
              )}
              {isAuthenticated && (
                <Link href="/orders" onClick={closeMobile} className="py-2.5 text-sm font-medium text-gray-700 hover:text-blue-600">
                  Orders
                </Link>
              )}
            </nav>

            {isAuthenticated ? (
              <div className="flex flex-col divide-y divide-gray-100 border-t border-gray-200 pt-2">
                <Link href="/profile" onClick={closeMobile} className="py-2.5 text-sm font-medium text-gray-700 hover:text-blue-600 flex items-center gap-2">
                  <User className="w-4 h-4" />
                  Profile Settings
                </Link>
                <button
                  onClick={handleLogout}
                  className="py-2.5 text-sm font-medium text-red-600 hover:text-red-700 flex items-center gap-2 text-left"
                >
                  <LogOut className="w-4 h-4" />
                  Logout
                </button>
              </div>
            ) : (
              <div className="flex gap-3 border-t border-gray-200 pt-3">
                <Link
                  href="/login"
                  onClick={closeMobile}
                  className="flex-1 text-center px-4 py-2 text-sm font-medium text-gray-700 border border-gray-300 rounded-md hover:bg-gray-50"
                >
                  Login
                </Link>
                <Link
                  href="/register"
                  onClick={closeMobile}
                  className="flex-1 text-center px-4 py-2 text-sm font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700"
                >
                  Sign Up
                </Link>
              </div>
            )}
          </div>
        </div>
      )}
    </header>
  );
}
