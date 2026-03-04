'use client';

import { ShoppingCart, Star } from 'lucide-react';
import { useCartStore } from '@/lib/store';
import Link from 'next/link';

interface ProductCardProps {
  product: {
    id: string;
    name: string;
    price: number | string;
    unit: string;
    stock: number;
    images?: string[];
    avgRating?: number;
    reviewCount?: number;
    farmer: {
      id: string;
      firstName: string;
      lastName: string;
    };
  };
}

export default function ProductCard({ product }: ProductCardProps) {
  const addItem = useCartStore((state) => state.addItem);

  const handleAddToCart = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    
    addItem({
      productId: product.id,
      name: product.name,
      price: typeof product.price === 'string' ? parseFloat(product.price) : product.price,
      quantity: 1,
      image: product.images?.[0],
      unit: product.unit,
      stock: product.stock,
      farmerId: product.farmer.id,
      farmerName: `${product.farmer.firstName} ${product.farmer.lastName}`,
    });
  };

  const price = typeof product.price === 'string' ? parseFloat(product.price) : product.price;

  return (
    <Link href={`/products/${product.id}`}>
      <div className="product-card group cursor-pointer">
        <div className="relative h-48 bg-gradient-to-br from-green-50 to-emerald-100 flex items-center justify-center overflow-hidden">
          {product.images && product.images.length > 0 ? (
            <img
              src={product.images[0]}
              alt={product.name}
              className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-300"
            />
          ) : (
            <div className="text-6xl">🌾</div>
          )}
          {product.stock < 10 && product.stock > 0 && (
            <div className="absolute top-2 right-2 bg-orange-500 text-white text-xs font-bold px-2 py-1 rounded-full">
              Only {product.stock} left!
            </div>
          )}
          {product.stock === 0 && (
            <div className="absolute inset-0 bg-gray-900 bg-opacity-50 flex items-center justify-center">
              <span className="text-white font-bold text-lg">Out of Stock</span>
            </div>
          )}
        </div>
        <div className="p-5">
          <h3 className="font-bold text-gray-900 mb-1 line-clamp-2">{product.name}</h3>
          <p className="text-sm text-gray-600 mb-3">
            {product.farmer.firstName} {product.farmer.lastName}
          </p>
          {product.avgRating && (
            <div className="flex items-center gap-1 mb-3">
              <Star className="w-4 h-4 fill-yellow-400 text-yellow-400" />
              <span className="text-sm font-medium">{product.avgRating.toFixed(1)}</span>
              {product.reviewCount && (
                <span className="text-xs text-gray-500">({product.reviewCount})</span>
              )}
            </div>
          )}
          <div className="flex items-center justify-between">
            <div>
              <span className="text-2xl font-extrabold text-green-600">
                ${price.toFixed(2)}
              </span>
              <span className="text-sm text-gray-500 ml-1">/{product.unit}</span>
            </div>
            <button
              onClick={handleAddToCart}
              disabled={product.stock === 0}
              className={`${
                product.stock === 0
                  ? 'bg-gray-300 cursor-not-allowed'
                  : 'bg-green-50 hover:bg-green-600 text-green-600 hover:text-white'
              } font-bold rounded-full transition-all px-5 py-2 text-sm flex items-center gap-2`}
            >
              <ShoppingCart className="w-4 h-4" />
              Add
            </button>
          </div>
        </div>
      </div>
    </Link>
  );
}
