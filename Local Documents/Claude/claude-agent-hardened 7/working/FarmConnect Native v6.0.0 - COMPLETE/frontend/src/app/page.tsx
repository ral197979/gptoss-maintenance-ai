'use client'

import { useState } from 'react'
import { Search, ChevronRight, Star } from 'lucide-react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'
import { useAuthStore } from '@/lib/store'

export default function HomePage() {
  const router = useRouter()
  const { user, isAuthenticated } = useAuthStore()
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedCategory, setSelectedCategory] = useState('vegetables')

  const categories = [
    { id: 'vegetables', label: 'Vegetables' },
    { id: 'fruits', label: 'Fruits' },
    { id: 'dairy', label: 'Dairy' },
    { id: 'grains', label: 'Grains' },
    { id: 'herbs', label: 'Herbs' }
  ]

  const products = [
    { id: 1, name: 'Heirloom Tomatoes', farm: 'Green Acres Farm', price: 3.99, unit: 'lb', stock: 45, rating: 4.8 },
    { id: 2, name: 'Farm Fresh Eggs', farm: 'Sunrise Poultry', price: 4.50, unit: 'dozen', stock: 32, rating: 4.9 },
    { id: 3, name: 'Raw Wildflower Honey', farm: 'Busy Bee Apiaries', price: 12.00, unit: 'jar', stock: 18, rating: 5.0 },
    { id: 4, name: 'Organic Lettuce Mix', farm: 'Valley Greens', price: 2.50, unit: 'bag', stock: 67, rating: 4.7 },
    { id: 5, name: 'Fresh Strawberries', farm: 'Berry Farms', price: 5.99, unit: 'pint', stock: 28, rating: 4.9 },
    { id: 6, name: 'Artisan Sourdough', farm: 'Local Bakery', price: 6.50, unit: 'loaf', stock: 15, rating: 4.8 }
  ]

  const recentOrders = [
    { id: 1, name: 'Raw Wildflower Honey', farm: 'Busy Bee Apiaries', status: 'Delivered', price: 12.00, date: '2 days ago' },
    { id: 2, name: 'Organic Lettuce Mix', farm: 'Valley Greens', status: 'Out for delivery', price: 2.50, date: 'Today' },
    { id: 3, name: 'Heirloom Tomatoes', farm: 'Green Acres Farm', status: 'Processing', price: 7.98, date: 'Today' }
  ]

  return (
    <div className="min-h-screen bg-gray-50">
      <section className="bg-white border-b border-gray-200 py-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6">
          <h1 className="text-2xl font-bold text-gray-900 mb-1">
            {isAuthenticated && user?.firstName ? `Welcome back, ${user.firstName}` : 'Fresh from the Farm'}
          </h1>
          <p className="text-gray-500 mb-6">Browse fresh, local produce from trusted farmers.</p>
          <div className="relative max-w-xl">
            <input
              type="search"
              aria-label="Search products and farms"
              placeholder="Search products, farms..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && searchQuery.trim()) {
                  router.push(`/products?search=${encodeURIComponent(searchQuery.trim())}`)
                }
              }}
              className="w-full px-4 py-2.5 pl-10 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-100 focus:border-blue-500 text-sm"
            />
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
          </div>
        </div>
      </section>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
          <div className="stat-card">
            <div className="text-2xl font-bold text-gray-900">12</div>
            <div className="text-sm text-gray-500">Orders</div>
          </div>
          <div className="stat-card">
            <div className="text-2xl font-bold text-gray-900">$247</div>
            <div className="text-sm text-gray-500">This Month</div>
          </div>
          <div className="stat-card">
            <div className="text-2xl font-bold text-gray-900">4.9</div>
            <div className="text-sm text-gray-500">Rating</div>
          </div>
          <div className="stat-card">
            <div className="text-2xl font-bold text-gray-900">89</div>
            <div className="text-sm text-gray-500">Reviews</div>
          </div>
        </div>

        <section className="mb-8">
          <h2 className="text-lg font-semibold text-gray-900 mb-4">Shop by Category</h2>
          <div className="flex gap-2 overflow-x-auto pb-2">
            {categories.map((category) => (
              <button
                key={category.id}
                onClick={() => setSelectedCategory(category.id)}
                aria-pressed={selectedCategory === category.id}
                className={`flex-shrink-0 px-4 py-2 rounded-md font-medium text-sm transition-colors ${
                  selectedCategory === category.id
                    ? 'bg-blue-600 text-white'
                    : 'bg-white text-gray-600 border border-gray-200 hover:bg-gray-50'
                }`}
              >
                {category.label}
              </button>
            ))}
          </div>
        </section>

        <section className="mb-8">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold text-gray-900">Featured Products</h2>
            <Link href="/products" className="text-blue-600 font-medium text-sm hover:text-blue-700 flex items-center gap-1">
              See All <ChevronRight className="w-4 h-4" />
            </Link>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
            {products.map((product) => (
              <div key={product.id} className="product-card">
                <div className="h-32 bg-gray-100 flex items-center justify-center text-gray-400 text-sm">
                  {product.name.split(' ')[0]}
                </div>
                <div className="p-4">
                  <h3 className="font-semibold text-gray-900 text-sm mb-1 truncate">{product.name}</h3>
                  <p className="text-gray-500 text-xs mb-2">{product.farm}</p>
                  <div className="flex items-center gap-1 mb-2">
                    <Star className="w-3 h-3 text-yellow-500 fill-yellow-500" />
                    <span className="text-xs font-medium text-gray-600">{product.rating}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-base font-bold text-gray-900">${product.price}</span>
                    <button className="px-3 py-1.5 text-xs font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors">
                      Add
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section>
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold text-gray-900">Recent Orders</h2>
            <Link href="/orders" className="text-blue-600 font-medium text-sm flex items-center gap-1">
              View All <ChevronRight className="w-4 h-4" />
            </Link>
          </div>
          <div className="bg-white rounded-lg border border-gray-200 divide-y divide-gray-100">
            {recentOrders.map((order) => (
              <div key={order.id} className="flex items-center justify-between p-4 hover:bg-gray-50 transition-colors">
                <div>
                  <h3 className="font-medium text-gray-900 text-sm">{order.name}</h3>
                  <p className="text-gray-500 text-xs">{order.farm} &middot; {order.date}</p>
                </div>
                <div className="flex items-center gap-4">
                  <span className={`text-xs font-medium px-2 py-1 rounded-md ${
                    order.status === 'Delivered' ? 'bg-green-50 text-green-700' :
                    order.status === 'Processing' ? 'bg-yellow-50 text-yellow-700' :
                    'bg-blue-50 text-blue-700'
                  }`}>
                    {order.status}
                  </span>
                  <span className="font-semibold text-gray-900">${order.price.toFixed(2)}</span>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  )
}
