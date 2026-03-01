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

  return (
    <nav className="bg-white shadow-lg">
      <div className="container-custom">
        <div className="flex justify-between items-center h-16">
          <Link to="/" className="text-2xl font-bold text-primary-600">{marketplaceInfo?.marketplace_name || 'Marketplace'}</Link>
          <div className="hidden md:flex space-x-6">
            <Link to="/listings" className="text-gray-700 hover:text-primary-600">Browse</Link>
            {isAuthenticated ? (
              <>
                <Link to="/dashboard" className="text-gray-700 hover:text-primary-600">Dashboard</Link>
                <Link to="/messages" className="text-gray-700 hover:text-primary-600">Messages</Link>
                <Link to="/notifications" className="text-gray-700 hover:text-primary-600"><FiBell className="inline" /></Link>
                <div className="relative group">
                  <button className="text-gray-700 hover:text-primary-600 flex items-center"><FiUser className="mr-1" /> {user?.first_name || 'Account'}</button>
                  <div className="absolute right-0 mt-2 w-48 bg-white rounded-lg shadow-lg py-2 hidden group-hover:block">
                    <Link to="/profile" className="block px-4 py-2 text-gray-700 hover:bg-gray-100">Profile</Link>
                    <Link to="/settings" className="block px-4 py-2 text-gray-700 hover:bg-gray-100">Settings</Link>
                    {user?.role === 'admin' && <Link to="/admin" className="block px-4 py-2 text-gray-700 hover:bg-gray-100">Admin</Link>}
                    <button onClick={handleLogout} className="w-full text-left block px-4 py-2 text-gray-700 hover:bg-gray-100"><FiLogOut className="inline mr-2" />Logout</button>
                  </div>
                </div>
              </>
            ) : (
              <>
                <Link to="/login" className="text-gray-700 hover:text-primary-600">Login</Link>
                <Link to="/register" className="btn-primary">Sign Up</Link>
              </>
            )}
          </div>
          <button className="md:hidden" onClick={() => setMobileMenuOpen(!mobileMenuOpen)}>{mobileMenuOpen ? <FiX size={24} /> : <FiMenu size={24} />}</button>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;
