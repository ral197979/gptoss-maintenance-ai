import React from 'react';
import { Link } from 'react-router-dom';

const Footer = ({ marketplaceInfo }) => {
  return (
    <footer className="bg-gray-900 text-white py-8 mt-12">
      <div className="container-custom">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
          <div><h4 className="font-bold mb-4">{marketplaceInfo?.marketplace_name || 'Marketplace'}</h4><p className="text-gray-400">Universal marketplace platform</p></div>
          <div><h4 className="font-bold mb-4">Company</h4><ul className="space-y-2"><li><Link to="/about" className="text-gray-400 hover:text-white">About</Link></li><li><Link to="/contact" className="text-gray-400 hover:text-white">Contact</Link></li></ul></div>
          <div><h4 className="font-bold mb-4">Support</h4><ul className="space-y-2"><li><Link to="/help" className="text-gray-400 hover:text-white">Help Center</Link></li><li><Link to="/terms" className="text-gray-400 hover:text-white">Terms</Link></li></ul></div>
          <div><h4 className="font-bold mb-4">Connect</h4><p className="text-gray-400">Follow us on social media</p></div>
        </div>
        <div className="border-t border-gray-800 mt-8 pt-8 text-center text-gray-400"><p>&copy; 2025 {marketplaceInfo?.marketplace_name}. All rights reserved.</p></div>
      </div>
    </footer>
  );
};

export default Footer;
