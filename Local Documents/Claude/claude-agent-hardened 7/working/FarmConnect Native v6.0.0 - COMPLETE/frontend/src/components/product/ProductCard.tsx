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
        <div className="relative h-48 bg-gray-100 flex items-center justify-center overflow-hidden">
          {product.images && product.images.length > 0 ? (
            <img
              src={product.images[0]}
              alt={product.name}
              className="w-full h-full object-cover"
            />
          ) : (
            <span className="text-sm text-gray-400 font-medium">{product.name.split(' ')[0]}</span>
          )}
          {product.stock < 10 && product.stock > 0 && (
            <div className="absolute top-2 right-2 bg-orange-500 text-white text-xs font-medium px-2 py-0.5 rounded-md">
              {product.stock} left
            </div>
          )}
          {product.stock === 0 && (
            <div className="absolute inset-0 bg-gray-900/50 flex items-center justify-center">
              <span className="text-white font-semibold text-sm">Out of Stock</span>
            </div>
          )}
        </div>
        <div className="p-4">
          <h3 className="font-semibold text-gray-900 text-sm mb-1 line-clamp-2">{product.name}</h3>
          <p className="text-xs text-gray-500 mb-2">
            {product.farmer.firstName} {product.farmer.lastName}
          </p>
          {product.avgRating && (
            <div className="flex items-center gap-1 mb-2">
              <Star className="w-3 h-3 fill-yellow-500 text-yellow-500" />
              <span className="text-xs font-medium text-gray-600">{product.avgRating.toFixed(1)}</span>
              {product.reviewCount && (
                <span className="text-xs text-gray-400">({product.reviewCount})</span>
              )}
            </div>
          )}
          <div className="flex items-center justify-between">
            <div>
              <span className="text-base font-bold text-gray-900">
                ${price.toFixed(2)}
              </span>
              <span className="text-xs text-gray-500 ml-1">/{product.unit}</span>
            </div>
            <button
              onClick={handleAddToCart}
              disabled={product.stock === 0}
              className={`${
                product.stock === 0
                  ? 'bg-gray-200 cursor-not-allowed text-gray-400'
                  : 'bg-blue-600 hover:bg-blue-700 text-white'
              } font-medium rounded-md transition-colors px-3 py-1.5 text-xs flex items-center gap-1.5`}
            >
              <ShoppingCart className="w-3 h-3" />
              Add
            </button>
          </div>
        </div>
      </div>
    </Link>
  );
}
