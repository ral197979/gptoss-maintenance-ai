'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import Link from 'next/link'
import { ChevronRight } from 'lucide-react'
import { useAuthStore } from '@/lib/store'
import { api } from '@/lib/api'

interface Product {
  id: string
  name: string
  price: number
  stock: number
  status: string
}

interface Order {
  id: string
  status: string
  total: number
  createdAt: string
}

interface Harvest {
  id: string
  cropType: string
  quantity: number
  status: string
  expectedDate: string
}

interface DashboardData {
  products: Product[]
  orders: Order[]
  harvests: Harvest[]
}

export default function DashboardPage() {
  const router = useRouter()
  const { user, isAuthenticated } = useAuthStore()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [data, setData] = useState<DashboardData>({
    products: [],
    orders: [],
    harvests: [],
  })

  // Render nothing until auth check completes (prevents flash of protected content)
  const [authChecked, setAuthChecked] = useState(false)

  useEffect(() => {
    if (!isAuthenticated) {
      router.replace('/login')
      return
    }
    if (user?.role !== 'FARMER') {
      router.replace('/')
      return
    }
    setAuthChecked(true)

    const fetchData = async () => {
      try {
        const [productsRes, ordersRes, harvestsRes] = await Promise.allSettled([
          api.products.getAll(),
          api.orders.getAll(),
          api.harvests.getAll(),
        ])

        setData({
          products:
            productsRes.status === 'fulfilled'
              ? (productsRes.value.data.data || productsRes.value.data || [])
              : [],
          orders:
            ordersRes.status === 'fulfilled'
              ? (ordersRes.value.data.data || ordersRes.value.data || [])
              : [],
          harvests:
            harvestsRes.status === 'fulfilled'
              ? (harvestsRes.value.data.data || harvestsRes.value.data || [])
              : [],
        })
      } catch {
        setError('Failed to load dashboard data.')
      } finally {
        setLoading(false)
      }
    }

    fetchData()
  }, [isAuthenticated, user, router])

  // Don't render any content until auth is confirmed
  if (!authChecked) {
    return null
  }

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-sm text-gray-500">Loading dashboard...</div>
      </div>
    )
  }

  const activeProducts = data.products.filter((p) => p.stock > 0)
  const pendingOrders = data.orders.filter((o) => o.status === 'PENDING' || o.status === 'PROCESSING')
  const activeHarvests = data.harvests.filter((h) => h.status !== 'COMPLETED' && h.status !== 'CANCELLED')
  const totalRevenue = data.orders
    .filter((o) => o.status === 'DELIVERED' || o.status === 'COMPLETED')
    .reduce((sum, o) => sum + (o.total || 0), 0)

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
        <h1 className="text-xl font-bold text-gray-900 mb-1">
          Dashboard
        </h1>
        <p className="text-sm text-gray-500 mb-6">
          Welcome back, {user?.firstName}. Here is an overview of your farm.
        </p>

        {error && (
          <div role="alert" className="mb-4 p-3 bg-red-50 border border-red-200 rounded-md text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
          <div className="bg-white border border-gray-200 rounded-lg p-4">
            <div className="text-2xl font-bold text-gray-900">{data.products.length}</div>
            <div className="text-sm text-gray-500">Products Listed</div>
          </div>
          <div className="bg-white border border-gray-200 rounded-lg p-4">
            <div className="text-2xl font-bold text-gray-900">{pendingOrders.length}</div>
            <div className="text-sm text-gray-500">Pending Orders</div>
          </div>
          <div className="bg-white border border-gray-200 rounded-lg p-4">
            <div className="text-2xl font-bold text-gray-900">{activeHarvests.length}</div>
            <div className="text-sm text-gray-500">Active Harvests</div>
          </div>
          <div className="bg-white border border-gray-200 rounded-lg p-4">
            <div className="text-2xl font-bold text-gray-900">${totalRevenue.toFixed(0)}</div>
            <div className="text-sm text-gray-500">Revenue</div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Products */}
          <section>
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-base font-semibold text-gray-900">Your Products</h2>
              <Link href="/products" className="text-sm text-blue-600 hover:text-blue-700 flex items-center gap-1">
                View All <ChevronRight className="w-3 h-3" />
              </Link>
            </div>
            <div className="bg-white border border-gray-200 rounded-lg divide-y divide-gray-100">
              {activeProducts.length === 0 ? (
                <div className="p-4 text-sm text-gray-500">No products listed yet.</div>
              ) : (
                activeProducts.slice(0, 5).map((product) => (
                  <div key={product.id} className="flex items-center justify-between p-4">
                    <div>
                      <div className="text-sm font-medium text-gray-900">{product.name}</div>
                      <div className="text-xs text-gray-500">{product.stock} in stock</div>
                    </div>
                    <div className="text-sm font-semibold text-gray-900">${product.price.toFixed(2)}</div>
                  </div>
                ))
              )}
            </div>
          </section>

          {/* Recent Orders */}
          <section>
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-base font-semibold text-gray-900">Recent Orders</h2>
              <Link href="/orders" className="text-sm text-blue-600 hover:text-blue-700 flex items-center gap-1">
                View All <ChevronRight className="w-3 h-3" />
              </Link>
            </div>
            <div className="bg-white border border-gray-200 rounded-lg divide-y divide-gray-100">
              {data.orders.length === 0 ? (
                <div className="p-4 text-sm text-gray-500">No orders yet.</div>
              ) : (
                data.orders.slice(0, 5).map((order) => (
                  <div key={order.id} className="flex items-center justify-between p-4">
                    <div>
                      <div className="text-sm font-medium text-gray-900">Order #{order.id.slice(0, 8)}</div>
                      <div className="text-xs text-gray-500">
                        {order.createdAt ? new Date(order.createdAt).toLocaleDateString() : 'N/A'}
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      <span className={`text-xs font-medium px-2 py-1 rounded-md ${
                        order.status === 'DELIVERED' || order.status === 'COMPLETED'
                          ? 'bg-green-50 text-green-700'
                          : order.status === 'PENDING' || order.status === 'PROCESSING'
                          ? 'bg-yellow-50 text-yellow-700'
                          : order.status === 'CANCELLED'
                          ? 'bg-red-50 text-red-700'
                          : 'bg-blue-50 text-blue-700'
                      }`}>
                        {order.status}
                      </span>
                      <span className="text-sm font-semibold text-gray-900">${(order.total || 0).toFixed(2)}</span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </section>

          {/* Harvests */}
          <section className="lg:col-span-2">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-base font-semibold text-gray-900">Upcoming Harvests</h2>
              <Link href="/harvest" className="text-sm text-blue-600 hover:text-blue-700 flex items-center gap-1">
                Manage <ChevronRight className="w-3 h-3" />
              </Link>
            </div>
            <div className="bg-white border border-gray-200 rounded-lg divide-y divide-gray-100">
              {activeHarvests.length === 0 ? (
                <div className="p-4 text-sm text-gray-500">No active harvests.</div>
              ) : (
                activeHarvests.slice(0, 5).map((harvest) => (
                  <div key={harvest.id} className="flex items-center justify-between p-4">
                    <div>
                      <div className="text-sm font-medium text-gray-900">{harvest.cropType}</div>
                      <div className="text-xs text-gray-500">
                        {harvest.quantity} units &middot; Expected {harvest.expectedDate ? new Date(harvest.expectedDate).toLocaleDateString() : 'TBD'}
                      </div>
                    </div>
                    <span className={`text-xs font-medium px-2 py-1 rounded-md ${
                      harvest.status === 'READY' ? 'bg-green-50 text-green-700' :
                      harvest.status === 'GROWING' ? 'bg-yellow-50 text-yellow-700' :
                      'bg-blue-50 text-blue-700'
                    }`}>
                      {harvest.status}
                    </span>
                  </div>
                ))
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  )
}
