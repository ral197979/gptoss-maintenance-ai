'use client';

import { useState, useEffect } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { ShoppingCart, Star, Truck, Shield, ChevronLeft } from 'lucide-react';
import { api } from '@/lib/api';
import { useCartStore } from '@/lib/store';

interface Review {
  id: string;
  rating: number;
  comment?: string;
  user: {
    firstName: string;
    lastName: string;
  };
}

interface Product {
  id: string;
  name: string;
  description: string;
  price: string;
  unit: string;
  stock: number;
  images?: string[];
  avgRating: number;
  reviewCount: number;
  reviews?: Review[];
  farmer: {
    id: string;
    firstName: string;
    lastName: string;
  };
}

export default function ProductDetailPage() {
  const params = useParams();
  const router = useRouter();
  const [product, setProduct] = useState<Product | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [quantity, setQuantity] = useState(1);
  const addItem = useCartStore((state) => state.addItem);

  useEffect(() => {
    if (params.id) {
      fetchProduct();
    }
  }, [params.id]);

  const fetchProduct = async () => {
    try {
      setLoading(true);
      setError('');
      const response = await api.products.getOne(params.id as string);
      setProduct(response.data.data.product);
    } catch {
      setError('Failed to load product. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const handleAddToCart = () => {
    if (!product) return;

    addItem({
      productId: product.id,
      name: product.name,
      price: parseFloat(product.price),
      quantity,
      image: product.images?.[0],
      unit: product.unit,
      stock: product.stock,
      farmerId: product.farmer.id,
      farmerName: `${product.farmer.firstName} ${product.farmer.lastName}`,
    });

    router.push('/products');
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center" role="status" aria-label="Loading">
        <div className="animate-spin rounded-full h-8 w-8 border-2 border-blue-600 border-t-transparent"></div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center">
          <h2 className="text-xl font-semibold text-gray-900 mb-2">{error}</h2>
          <button
            onClick={() => fetchProduct()}
            className="text-blue-600 hover:text-blue-700 text-sm font-medium"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  if (!product) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center">
          <h2 className="text-xl font-semibold text-gray-900 mb-2">Product Not Found</h2>
          <button
            onClick={() => router.push('/products')}
            className="text-blue-600 hover:text-blue-700 text-sm font-medium"
          >
            Back to Products
          </button>
        </div>
      </div>
    );
  }

  const price = parseFloat(product.price);

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6">
        <button
          onClick={() => router.back()}
          className="flex items-center gap-1 text-gray-500 hover:text-gray-900 mb-5 text-sm"
        >
          <ChevronLeft className="w-4 h-4" />
          Back
        </button>

        <div className="grid md:grid-cols-2 gap-8 bg-white rounded-lg p-6 border border-gray-200">
          <div>
            <div className="relative h-80 bg-gray-100 rounded-md flex items-center justify-center overflow-hidden">
              {product.images && product.images.length > 0 && /^https?:\/\//i.test(product.images[0]) ? (
                <img
                  src={product.images[0]}
                  alt={product.name}
                  className="w-full h-full object-cover"
                  referrerPolicy="no-referrer"
                />
              ) : (
                <span className="text-sm text-gray-400 font-medium">{product.name}</span>
              )}
            </div>
          </div>

          <div>
            <div className="mb-5">
              <h1 className="text-2xl font-bold text-gray-900 mb-1">{product.name}</h1>
              <p className="text-gray-500 text-sm">
                By {product.farmer.firstName} {product.farmer.lastName}
              </p>
            </div>

            {product.avgRating > 0 && (
              <div className="flex items-center gap-2 mb-5">
                <div className="flex">
                  {[...Array(5)].map((_, i) => (
                    <Star
                      key={i}
                      className={`w-4 h-4 ${
                        i < Math.round(product.avgRating)
                          ? 'fill-yellow-500 text-yellow-500'
                          : 'text-gray-200'
                      }`}
                    />
                  ))}
                </div>
                <span className="text-sm text-gray-500">
                  {product.avgRating.toFixed(1)} ({product.reviewCount} reviews)
                </span>
              </div>
            )}

            <div className="mb-5">
              <div className="flex items-baseline gap-1">
                <span className="text-3xl font-bold text-gray-900">${price.toFixed(2)}</span>
                <span className="text-gray-500">/{product.unit}</span>
              </div>
            </div>

            <div className="mb-5">
              {product.stock > 0 ? (
                <div className="flex items-center gap-2 text-green-600 text-sm">
                  <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                  <span className="font-medium">In Stock ({product.stock} available)</span>
                </div>
              ) : (
                <div className="flex items-center gap-2 text-red-600 text-sm">
                  <div className="w-2 h-2 bg-red-500 rounded-full"></div>
                  <span className="font-medium">Out of Stock</span>
                </div>
              )}
            </div>

            <div className="mb-5">
              <h3 className="text-sm font-semibold text-gray-900 mb-1">Description</h3>
              <p className="text-gray-600 text-sm leading-relaxed">{product.description}</p>
            </div>

            {product.stock > 0 && (
              <div className="mb-5">
                <label className="block text-sm font-medium text-gray-700 mb-1">Quantity</label>
                <div className="flex items-center gap-3">
                  <button
                    aria-label="Decrease quantity"
                    onClick={() => setQuantity(Math.max(1, quantity - 1))}
                    className="w-8 h-8 flex items-center justify-center border border-gray-300 rounded-md hover:bg-gray-50 text-sm"
                  >
                    -
                  </button>
                  <span className="text-base font-semibold w-8 text-center">{quantity}</span>
                  <button
                    aria-label="Increase quantity"
                    onClick={() => setQuantity(Math.min(product.stock, quantity + 1))}
                    className="w-8 h-8 flex items-center justify-center border border-gray-300 rounded-md hover:bg-gray-50 text-sm"
                  >
                    +
                  </button>
                </div>
              </div>
            )}

            <button
              onClick={handleAddToCart}
              disabled={product.stock === 0}
              className={`w-full py-2.5 rounded-md font-semibold text-sm flex items-center justify-center gap-2 mb-4 ${
                product.stock === 0
                  ? 'bg-gray-200 text-gray-400 cursor-not-allowed'
                  : 'bg-blue-600 hover:bg-blue-700 text-white'
              }`}
            >
              <ShoppingCart className="w-4 h-4" />
              {product.stock === 0 ? 'Out of Stock' : 'Add to Cart'}
            </button>

            <div className="grid grid-cols-2 gap-4 pt-5 border-t border-gray-100">
              <div className="flex items-center gap-2">
                <Truck className="w-4 h-4 text-gray-400" />
                <div>
                  <div className="font-medium text-xs text-gray-900">Free Shipping</div>
                  <div className="text-xs text-gray-500">On orders over $50</div>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Shield className="w-4 h-4 text-gray-400" />
                <div>
                  <div className="font-medium text-xs text-gray-900">Quality Guarantee</div>
                  <div className="text-xs text-gray-500">100% fresh produce</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {product.reviews && product.reviews.length > 0 && (
          <div className="mt-6 bg-white rounded-lg p-6 border border-gray-200">
            <h2 className="text-lg font-semibold text-gray-900 mb-4">Customer Reviews</h2>
            <div className="divide-y divide-gray-100">
              {product.reviews.map((review) => (
                <div key={review.id} className="py-4 first:pt-0 last:pb-0">
                  <div className="flex items-center gap-2 mb-1.5">
                    <div className="flex">
                      {[...Array(5)].map((_, i) => (
                        <Star
                          key={i}
                          className={`w-3 h-3 ${
                            i < review.rating
                              ? 'fill-yellow-500 text-yellow-500'
                              : 'text-gray-200'
                          }`}
                        />
                      ))}
                    </div>
                    <span className="font-medium text-sm">
                      {review.user.firstName} {review.user.lastName}
                    </span>
                  </div>
                  {review.comment && (
                    <p className="text-gray-600 text-sm">{review.comment}</p>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
