'use client';

import { useState, useEffect } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { Package, Clock, CheckCircle, XCircle, Truck, ChevronLeft } from 'lucide-react';
import { api } from '@/lib/api';
import { useAuthStore } from '@/lib/store';

interface OrderItem {
  id: string;
  quantity: number;
  price: string;
  product: {
    id: string;
    name: string;
    description: string;
    images?: string[];
    unit: string;
    farmer: {
      id: string;
      firstName: string;
      lastName: string;
    };
  };
}

interface Order {
  id: string;
  orderNumber: string;
  status: string;
  total: string;
  subtotal: string;
  tax: string;
  shippingFee: string;
  shippingAddress: string;
  notes?: string;
  createdAt: string;
  updatedAt: string;
  items: OrderItem[];
  payment?: {
    id: string;
    method: string;
    status: string;
  };
}

export default function OrderDetailPage() {
  const params = useParams();
  const router = useRouter();
  const { isAuthenticated } = useAuthStore();
  const [order, setOrder] = useState<Order | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [cancelling, setCancelling] = useState(false);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push('/login?redirect=/orders');
      return;
    }
    if (params.id) {
      fetchOrder();
    }
  }, [params.id, isAuthenticated]);

  const fetchOrder = async () => {
    try {
      setLoading(true);
      setError('');
      const response = await api.orders.getOne(params.id as string);
      setOrder(response.data.data.order);
    } catch {
      setError('Failed to load order details.');
    } finally {
      setLoading(false);
    }
  };

  const handleCancel = async () => {
    if (!order || cancelling) return;
    setCancelling(true);
    try {
      await api.orders.cancel(order.id);
      await fetchOrder();
    } catch {
      setError('Failed to cancel order.');
    } finally {
      setCancelling(false);
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'PENDING': return <Clock className="w-5 h-5 text-yellow-500" />;
      case 'CONFIRMED':
      case 'PROCESSING': return <Package className="w-5 h-5 text-blue-500" />;
      case 'SHIPPED': return <Truck className="w-5 h-5 text-purple-500" />;
      case 'DELIVERED': return <CheckCircle className="w-5 h-5 text-green-500" />;
      case 'CANCELLED': return <XCircle className="w-5 h-5 text-red-500" />;
      default: return <Package className="w-5 h-5 text-gray-500" />;
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'PENDING': return 'bg-yellow-50 text-yellow-700';
      case 'CONFIRMED':
      case 'PROCESSING': return 'bg-blue-50 text-blue-700';
      case 'SHIPPED': return 'bg-purple-50 text-purple-700';
      case 'DELIVERED': return 'bg-green-50 text-green-700';
      case 'CANCELLED': return 'bg-red-50 text-red-700';
      default: return 'bg-gray-50 text-gray-700';
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center" role="status" aria-label="Loading order">
        <div className="animate-spin rounded-full h-8 w-8 border-2 border-blue-600 border-t-transparent"></div>
      </div>
    );
  }

  if (error && !order) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center">
          <h2 className="text-xl font-semibold text-gray-900 mb-2">{error}</h2>
          <button
            onClick={() => router.push('/orders')}
            className="text-blue-600 hover:text-blue-700 text-sm font-medium"
          >
            Back to Orders
          </button>
        </div>
      </div>
    );
  }

  if (!order) return null;

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="max-w-4xl mx-auto px-4 sm:px-6 py-6">
        <button
          onClick={() => router.push('/orders')}
          className="flex items-center gap-1 text-gray-500 hover:text-gray-900 mb-5 text-sm"
        >
          <ChevronLeft className="w-4 h-4" />
          Back to Orders
        </button>

        {error && (
          <div role="alert" className="mb-4 p-3 bg-red-50 border border-red-200 rounded-md text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="bg-white rounded-lg border border-gray-200 p-6 mb-6">
          <div className="flex items-start justify-between mb-4">
            <div>
              <h1 className="text-xl font-bold text-gray-900">Order #{order.orderNumber}</h1>
              <p className="text-sm text-gray-500 mt-1">
                Placed on {new Date(order.createdAt).toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' })}
              </p>
            </div>
            <div className="flex items-center gap-2">
              {getStatusIcon(order.status)}
              <span className={`px-3 py-1 rounded-md text-sm font-medium ${getStatusColor(order.status)}`}>
                {order.status}
              </span>
            </div>
          </div>

          {order.status === 'PENDING' && (
            <button
              onClick={handleCancel}
              disabled={cancelling}
              className="text-sm text-red-600 hover:text-red-700 font-medium disabled:opacity-50"
            >
              {cancelling ? 'Cancelling...' : 'Cancel Order'}
            </button>
          )}
        </div>

        <div className="bg-white rounded-lg border border-gray-200 p-6 mb-6">
          <h2 className="text-base font-semibold text-gray-900 mb-4">Items</h2>
          <div className="divide-y divide-gray-100">
            {order.items.map((item) => (
              <div key={item.id} className="flex gap-4 py-4 first:pt-0 last:pb-0">
                <div className="w-16 h-16 bg-gray-100 rounded-md flex items-center justify-center flex-shrink-0 overflow-hidden">
                  {item.product.images?.[0] && /^https?:\/\//i.test(item.product.images[0]) ? (
                    <img
                      src={item.product.images[0]}
                      alt={item.product.name}
                      className="w-full h-full object-cover"
                      referrerPolicy="no-referrer"
                    />
                  ) : (
                    <span className="text-xs text-gray-400 font-medium">
                      {item.product.name.split(' ')[0]}
                    </span>
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <h3 className="font-medium text-sm text-gray-900">{item.product.name}</h3>
                  <p className="text-xs text-gray-500 mt-0.5">
                    by {item.product.farmer.firstName} {item.product.farmer.lastName}
                  </p>
                  <p className="text-xs text-gray-500 mt-0.5">
                    Qty: {item.quantity} {item.product.unit}
                  </p>
                </div>
                <div className="text-right">
                  <span className="font-semibold text-sm text-gray-900">
                    ${(parseFloat(item.price) * item.quantity).toFixed(2)}
                  </span>
                  <p className="text-xs text-gray-500 mt-0.5">${parseFloat(item.price).toFixed(2)} each</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="bg-white rounded-lg border border-gray-200 p-6 mb-6">
          <h2 className="text-base font-semibold text-gray-900 mb-4">Order Summary</h2>
          <div className="space-y-2 text-sm">
            <div className="flex justify-between text-gray-600">
              <span>Subtotal</span>
              <span>${parseFloat(order.subtotal || '0').toFixed(2)}</span>
            </div>
            <div className="flex justify-between text-gray-600">
              <span>Tax</span>
              <span>${parseFloat(order.tax || '0').toFixed(2)}</span>
            </div>
            <div className="flex justify-between text-gray-600">
              <span>Shipping</span>
              <span>{parseFloat(order.shippingFee || '0') === 0 ? 'Free' : `$${parseFloat(order.shippingFee).toFixed(2)}`}</span>
            </div>
            <div className="flex justify-between font-bold text-gray-900 pt-2 border-t border-gray-100 text-base">
              <span>Total</span>
              <span>${parseFloat(order.total).toFixed(2)}</span>
            </div>
          </div>
        </div>

        {order.shippingAddress && (
          <div className="bg-white rounded-lg border border-gray-200 p-6 mb-6">
            <h2 className="text-base font-semibold text-gray-900 mb-2">Shipping Address</h2>
            <p className="text-sm text-gray-600">{typeof order.shippingAddress === 'string' ? order.shippingAddress : JSON.stringify(order.shippingAddress)}</p>
          </div>
        )}

        {order.payment && (
          <div className="bg-white rounded-lg border border-gray-200 p-6">
            <h2 className="text-base font-semibold text-gray-900 mb-2">Payment</h2>
            <div className="text-sm text-gray-600 space-y-1">
              <p>Method: {order.payment.method}</p>
              <p>Status: <span className="font-medium">{order.payment.status}</span></p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
