import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useAuth } from '../../contexts/AuthContext';
import { FiMenu, FiX, FiBell, FiUser, FiLogOut } from 'react-icons/fi';

const Navbar = ({ marketplaceInfo }) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const { user, isAuthenticated, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = async () => {
    await logout();
    navigate('/login');
  };

  const closeMobile = () => setMobileMenuOpen(false);

  return (
    <nav className="bg-white border-b border-gray-200">
      <div className="container-custom">
        <div className="flex justify-between items-center h-14">
          <Link to="/" className="text-lg font-semibold text-gray-900">
            {marketplaceInfo?.marketplace_name || 'CoachConnect'}
          </Link>

          <div className="hidden md:flex items-center space-x-4">
            <Link to="/listings" className="text-sm text-gray-600 hover:text-gray-900">Browse</Link>
            {isAuthenticated ? (
              <>
                <Link to="/dashboard" className="text-sm text-gray-600 hover:text-gray-900">Dashboard</Link>
                <Link to="/messages" className="text-sm text-gray-600 hover:text-gray-900">Messages</Link>
                <Link to="/notifications" className="text-sm text-gray-600 hover:text-gray-900">
                  <FiBell size={16} />
                </Link>
                <div className="relative group">
                  <button className="text-sm text-gray-600 hover:text-gray-900 flex items-center">
                    <FiUser className="mr-1" size={16} />
                    {user?.first_name || 'Account'}
                  </button>
                  <div className="absolute right-0 mt-2 w-44 bg-white border border-gray-200 rounded py-1 hidden group-hover:block z-50">
                    <Link to="/profile" className="block px-3 py-2 text-sm text-gray-700 hover:bg-gray-50">Profile</Link>
                    <Link to="/settings" className="block px-3 py-2 text-sm text-gray-700 hover:bg-gray-50">Settings</Link>
                    {user?.role === 'admin' && (
                      <Link to="/admin" className="block px-3 py-2 text-sm text-gray-700 hover:bg-gray-50">Admin</Link>
                    )}
                    <button
                      onClick={handleLogout}
                      className="w-full text-left px-3 py-2 text-sm text-gray-700 hover:bg-gray-50 flex items-center"
                    >
                      <FiLogOut className="mr-2" size={14} />
                      Logout
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <>
                <Link to="/login" className="text-sm text-gray-600 hover:text-gray-900">Login</Link>
                <Link to="/register" className="btn-primary text-sm">Sign Up</Link>
              </>
            )}
          </div>

          <button
            className="md:hidden p-1 text-gray-600 hover:text-gray-900"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            aria-label="Toggle menu"
          >
            {mobileMenuOpen ? <FiX size={22} /> : <FiMenu size={22} />}
          </button>
        </div>

        {mobileMenuOpen && (
          <div className="md:hidden border-t border-gray-200 py-2">
            <Link to="/listings" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
              Browse
            </Link>
            {isAuthenticated ? (
              <>
                <Link to="/dashboard" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                  Dashboard
                </Link>
                <Link to="/messages" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                  Messages
                </Link>
                <Link to="/notifications" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                  Notifications
                </Link>
                <Link to="/profile" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                  Profile
                </Link>
                <Link to="/settings" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                  Settings
                </Link>
                {user?.role === 'admin' && (
                  <Link to="/admin" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                    Admin
                  </Link>
                )}
                <button
                  onClick={() => { closeMobile(); handleLogout(); }}
                  className="w-full text-left px-2 py-2 text-sm text-gray-700 hover:bg-gray-50 flex items-center"
                >
                  <FiLogOut className="mr-2" size={14} />
                  Logout
                </button>
              </>
            ) : (
              <>
                <Link to="/login" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                  Login
                </Link>
                <Link to="/register" onClick={closeMobile} className="block px-2 py-2 text-sm text-gray-700 hover:bg-gray-50">
                  Sign Up
                </Link>
              </>
            )}
          </div>
        )}
      </div>
    </nav>
  );
};

export default Navbar;
