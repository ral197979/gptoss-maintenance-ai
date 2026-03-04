'use client'

import { useState, useEffect } from 'react'
import { ShoppingCart, Search, ChevronRight, Menu, Bell, User } from 'lucide-react'

export default function HomePage() {
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedCategory, setSelectedCategory] = useState('vegetables')
  const [isMobile, setIsMobile] = useState(false)
  const [showMobileMenu, setShowMobileMenu] = useState(false)

  useEffect(() => {
    const checkDevice = () => setIsMobile(window.innerWidth < 768)
    checkDevice()
    window.addEventListener('resize', checkDevice)
    
    // Register service worker for PWA
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('/service-worker.js')
        .then(() => console.log('Service Worker registered'))
        .catch(err => console.log('Service Worker registration failed:', err))
    }
    
    return () => window.removeEventListener('resize', checkDevice)
  }, [])

  const categories = [
    { id: 'vegetables', label: 'Vegetables', icon: '🥕' },
    { id: 'fruits', label: 'Fruits', icon: '🍎' },
    { id: 'dairy', label: 'Dairy', icon: '🥛' },
    { id: 'grains', label: 'Grains', icon: '🌾' },
    { id: 'herbs', label: 'Herbs', icon: '🌿' }
  ]

  const products = [
    { id: 1, name: 'Heirloom Tomatoes', farm: 'Green Acres Farm', price: 3.99, unit: 'lb', icon: '🍅', stock: 45, rating: 4.8 },
    { id: 2, name: 'Farm Fresh Eggs', farm: 'Sunrise Poultry', price: 4.50, unit: 'dozen', icon: '🥚', stock: 32, rating: 4.9 },
    { id: 3, name: 'Raw Wildflower Honey', farm: 'Busy Bee Apiaries', price: 12.00, unit: 'jar', icon: '🍯', stock: 18, rating: 5.0 },
    { id: 4, name: 'Organic Lettuce Mix', farm: 'Valley Greens', price: 2.50, unit: 'bag', icon: '🥬', stock: 67, rating: 4.7 },
    { id: 5, name: 'Fresh Strawberries', farm: 'Berry Farms', price: 5.99, unit: 'pint', icon: '🍓', stock: 28, rating: 4.9 },
    { id: 6, name: 'Artisan Sourdough', farm: 'Local Bakery', price: 6.50, unit: 'loaf', icon: '🍞', stock: 15, rating: 4.8 }
  ]

  const recentOrders = [
    { id: 1, name: 'Raw Wildflower Honey', farm: 'Busy Bee Apiaries', status: 'Delivered', price: 12.00, icon: '🍯', date: '2 days ago' },
    { id: 2, name: 'Organic Lettuce Mix', farm: 'Valley Greens', status: 'Out for delivery', price: 2.50, icon: '🥬', date: 'Today' },
    { id: 3, name: 'Heirloom Tomatoes', farm: 'Green Acres Farm', status: 'Processing', price: 7.98, icon: '🍅', date: 'Today' }
  ]

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Mobile Header */}
      {isMobile && (
        <header className="lg:hidden fixed top-0 left-0 right-0 bg-white border-b border-gray-200 z-50">
          <div className="flex items-center justify-between px-4 py-3">
            <button onClick={() => setShowMobileMenu(!showMobileMenu)} className="p-2 -ml-2 rounded-lg hover:bg-gray-100 active:bg-gray-200 transition-colors">
              <Menu className="w-6 h-6 text-gray-700" />
            </button>
            <h1 className="text-lg font-bold text-gray-900">FarmConnect</h1>
            <div className="flex items-center gap-2">
              <button className="p-2 rounded-lg hover:bg-gray-100 relative">
                <Bell className="w-5 h-5 text-gray-700" />
                <span className="absolute top-1 right-1 w-2 h-2 bg-green-500 rounded-full"></span>
              </button>
              <button className="p-2 rounded-lg hover:bg-gray-100">
                <ShoppingCart className="w-5 h-5 text-gray-700" />
              </button>
            </div>
          </div>
        </header>
      )}

      {/* Desktop Header */}
      {!isMobile && (
        <header className="hidden lg:block bg-white border-b border-gray-200 sticky top-0 z-50">
          <div className="max-w-7xl mx-auto px-6 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-8">
                <h1 className="text-2xl font-bold gradient-green bg-clip-text text-transparent">🌾 FarmConnect</h1>
                <nav className="flex items-center gap-6">
                  <a href="#" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">Home</a>
                  <a href="#" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">Products</a>
                  <a href="#" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">Farms</a>
                  <a href="#" className="text-sm font-medium text-gray-700 hover:text-green-600 transition-colors">About</a>
                </nav>
              </div>
              <div className="flex items-center gap-4">
                <div className="relative w-80">
                  <input type="text" placeholder="Search products, farms..." className="w-full px-4 py-2 pl-10 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-green-500" />
                  <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
                </div>
                <button className="p-2 hover:bg-gray-100 rounded-lg relative">
                  <Bell className="w-5 h-5 text-gray-700" />
                  <span className="absolute top-1 right-1 w-2 h-2 bg-green-500 rounded-full"></span>
                </button>
                <button className="p-2 hover:bg-gray-100 rounded-lg relative">
                  <ShoppingCart className="w-5 h-5 text-gray-700" />
                  <span className="absolute -top-1 -right-1 bg-green-600 text-white text-xs font-bold rounded-full w-5 h-5 flex items-center justify-center">3</span>
                </button>
                <button className="p-2 hover:bg-gray-100 rounded-lg">
                  <User className="w-5 h-5 text-gray-700" />
                </button>
              </div>
            </div>
          </div>
        </header>
      )}

      {/* Hero */}
      <section className={`gradient-hero relative overflow-hidden ${isMobile ? 'mt-14 pt-8 pb-12' : 'pt-12 pb-16'}`}>
        <div className="absolute inset-0 bg-gradient-to-br from-white/10 via-transparent to-transparent" />
        <div className={`${isMobile ? 'px-4' : 'max-w-7xl mx-auto px-6'} relative z-10`}>
          <div className="animate-fade-in">
            <h1 className={`${isMobile ? 'text-3xl' : 'text-5xl lg:text-6xl'} font-extrabold text-white mb-3`}>
              {isMobile ? 'Hello, Sarah! 👋' : 'Good morning, Sarah! 👋'}
            </h1>
            <p className={`${isMobile ? 'text-base' : 'text-xl'} text-white/90 mb-8`}>Ready to discover fresh, local produce today?</p>
            {isMobile && (
              <div className="relative">
                <input type="search" placeholder="Search fresh produce..." value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)} className="w-full px-4 py-4 pr-12 rounded-2xl bg-white/15 backdrop-blur-md border border-white/25 text-white placeholder-white/70 focus:outline-none focus:bg-white/20" />
                <Search className="absolute right-4 top-1/2 -translate-y-1/2 text-white/70 w-5 h-5" />
              </div>
            )}
          </div>
        </div>
      </section>

      <div className={`${isMobile ? 'px-4 py-6' : 'max-w-7xl mx-auto px-6 py-8'}`}>
        {/* Stats */}
        <div className={`grid ${isMobile ? 'grid-cols-2' : 'grid-cols-2 md:grid-cols-4'} gap-3 md:gap-5 mb-10`}>
          <div className="stat-card">
            <div className={`flex ${isMobile ? 'flex-col items-center text-center' : 'items-center justify-between'}`}>
              <div>
                <div className={`${isMobile ? 'text-3xl' : 'text-4xl'} font-extrabold text-gray-900 mb-1`}>12</div>
                <div className={`${isMobile ? 'text-xs' : 'text-sm'} font-medium text-gray-600`}>Orders</div>
              </div>
              {!isMobile && <div className="text-5xl">🚚</div>}
            </div>
          </div>
          <div className="stat-card">
            <div className={`flex ${isMobile ? 'flex-col items-center text-center' : 'items-center justify-between'}`}>
              <div>
                <div className={`${isMobile ? 'text-3xl' : 'text-4xl'} font-extrabold text-gray-900 mb-1`}>$247</div>
                <div className={`${isMobile ? 'text-xs' : 'text-sm'} font-medium text-gray-600`}>This Month</div>
              </div>
              {!isMobile && <div className="text-5xl">💰</div>}
            </div>
          </div>
          {!isMobile && (
            <>
              <div className="stat-card"><div className="flex items-center justify-between"><div><div className="text-4xl font-extrabold text-gray-900 mb-1">4.9</div><div className="text-sm font-medium text-gray-600">Rating</div></div><div className="text-5xl">⭐</div></div></div>
              <div className="stat-card"><div className="flex items-center justify-between"><div><div className="text-4xl font-extrabold text-gray-900 mb-1">89</div><div className="text-sm font-medium text-gray-600">Reviews</div></div><div className="text-5xl">📝</div></div></div>
            </>
          )}
        </div>

        {/* Categories */}
        <section className="mb-10">
          <h2 className={`${isMobile ? 'text-xl' : 'text-2xl'} font-bold text-gray-900 mb-5`}>Shop by Category</h2>
          <div className="flex gap-3 overflow-x-auto pb-2 -mx-4 px-4 md:mx-0 md:px-0">
            {categories.map((category) => (
              <button key={category.id} onClick={() => setSelectedCategory(category.id)} className={`flex-shrink-0 px-4 md:px-6 py-3 rounded-full font-semibold text-sm transition-all ${selectedCategory === category.id ? 'bg-green-600 text-white shadow-lg' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'}`}>
                <span className="mr-2">{category.icon}</span>{category.label}
              </button>
            ))}
          </div>
        </section>

        {/* Products */}
        <section className="mb-10">
          <div className="flex items-center justify-between mb-5">
            <h2 className={`${isMobile ? 'text-xl' : 'text-2xl'} font-bold text-gray-900`}>Featured Products</h2>
            <button className="text-green-600 font-semibold text-sm hover:text-green-700 flex items-center gap-1">See All <ChevronRight className="w-4 h-4" /></button>
          </div>
          <div className={`grid ${isMobile ? 'grid-cols-2' : 'grid-cols-2 md:grid-cols-3 lg:grid-cols-6'} gap-3 md:gap-5`}>
            {products.map((product) => (
              <div key={product.id} className="product-card">
                <div className={`${isMobile ? 'h-32' : 'h-40'} bg-gradient-to-br from-green-50 to-emerald-100 flex items-center justify-center ${isMobile ? 'text-5xl' : 'text-6xl'}`}>{product.icon}</div>
                <div className={isMobile ? 'p-3' : 'p-5'}>
                  <h3 className={`font-bold text-gray-900 mb-1 ${isMobile ? 'text-sm' : 'text-base'}`}>{product.name}</h3>
                  <p className={`text-gray-600 mb-3 ${isMobile ? 'text-xs' : 'text-sm'}`}>{product.farm}</p>
                  {!isMobile && <div className="flex items-center gap-1 mb-3"><span className="text-yellow-400">★</span><span className="text-sm font-medium">{product.rating}</span></div>}
                  <div className="flex items-center justify-between">
                    <span className={`${isMobile ? 'text-lg' : 'text-xl'} font-extrabold text-green-600`}>${product.price}</span>
                    <button className={`bg-green-50 hover:bg-green-600 text-green-600 hover:text-white font-bold rounded-full transition-all ${isMobile ? 'px-3 py-1.5 text-xs' : 'px-5 py-2 text-sm'}`}>Add</button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Orders */}
        <section className={isMobile ? 'mb-20' : ''}>
          <div className="flex items-center justify-between mb-5">
            <h2 className={`${isMobile ? 'text-xl' : 'text-2xl'} font-bold text-gray-900`}>Recent Orders</h2>
            <button className="text-green-600 font-semibold text-sm flex items-center gap-1">View All <ChevronRight className="w-4 h-4" /></button>
          </div>
          <div className="space-y-4">
            {recentOrders.map((order) => (
              <div key={order.id} className="bg-white p-4 md:p-5 rounded-3xl card-shadow hover:card-shadow-hover transition-all cursor-pointer border border-gray-50">
                <div className="flex items-center gap-4">
                  <div className={isMobile ? 'text-3xl' : 'text-4xl'}>{order.icon}</div>
                  <div className="flex-1">
                    <h3 className={`font-bold text-gray-900 ${isMobile ? 'text-sm' : 'text-base'}`}>{order.name}</h3>
                    <p className={`text-gray-600 ${isMobile ? 'text-xs' : 'text-sm'}`}>{isMobile ? order.status : `${order.farm} • ${order.status}`}</p>
                  </div>
                  <div className={`${isMobile ? 'text-lg' : 'text-xl'} font-extrabold text-green-600`}>${order.price.toFixed(2)}</div>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Mobile Nav */}
      {isMobile && (
        <nav className="fixed bottom-0 left-0 right-0 bg-white border-t border-gray-200 z-50">
          <div className="grid grid-cols-5 px-2 py-2">
            {[{icon:'🏠',label:'Home',active:true},{icon:'🛒',label:'Market'},{icon:'💰',label:'Finance'},{icon:'📊',label:'Expenses'},{icon:'👤',label:'Profile'}].map((item, i) => (
              <button key={i} className={`flex flex-col items-center gap-1 py-2 rounded-xl transition-colors ${item.active ? 'text-green-600 bg-green-50' : 'text-gray-600'}`}>
                <span className="text-xl">{item.icon}</span>
                <span className="text-xs font-semibold">{item.label}</span>
              </button>
            ))}
          </div>
        </nav>
      )}
    </div>
  )
}
