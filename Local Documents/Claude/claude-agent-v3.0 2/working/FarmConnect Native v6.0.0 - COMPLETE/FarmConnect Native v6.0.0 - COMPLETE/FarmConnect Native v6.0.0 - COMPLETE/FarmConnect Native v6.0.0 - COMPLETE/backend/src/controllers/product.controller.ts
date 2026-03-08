import { Request, Response } from 'express';
import prisma from '../lib/prisma';
import logger from '../utils/logger';

interface AuthRequest extends Request {
  user?: {
    userId: string;
    email: string;
    role: string;
  };
}

export class ProductController {
  /**
   * Create new product
   * POST /api/products
   */
  async createProduct(req: AuthRequest, res: Response) {
    try {
      const farmerId = req.user?.userId;
      const {
        name,
        description,
        category,
        price,
        currency,
        unit,
        stock,
        images
      } = req.body;

      // Validate input
      if (!name || !description || !category || !price || !unit || !stock) {
        return res.status(400).json({
          success: false,
          error: 'Missing required fields'
        });
      }

      // Validate numeric fields
      const parsedPrice = parseFloat(price);
      const parsedStock = parseInt(stock, 10);
      if (isNaN(parsedPrice) || parsedPrice <= 0) {
        return res.status(400).json({ success: false, error: 'Invalid price' });
      }
      if (isNaN(parsedStock) || parsedStock < 0) {
        return res.status(400).json({ success: false, error: 'Invalid stock' });
      }

      // Check user is a farmer
      const user = await prisma.user.findUnique({
        where: { id: farmerId }
      });

      if (!user || (user.role !== 'FARMER' && user.role !== 'ADMIN')) {
        return res.status(403).json({
          success: false,
          error: 'Only farmers can create products'
        });
      }

      // Create product
      const product = await prisma.product.create({
        data: {
          name,
          description,
          category,
          price: parsedPrice,
          currency: currency || 'USD',
          unit,
          stock: parsedStock,
          images: Array.isArray(images)
            ? images.filter((img: unknown) => typeof img === 'string' && img.length < 2048).slice(0, 20)
            : [],
          farmerId: farmerId!,
          isActive: true
        },
        include: {
          farmer: {
            select: {
              id: true,
              firstName: true,
              lastName: true,
              email: true
            }
          }
        }
      });

      res.status(201).json({
        success: true,
        message: 'Product created successfully',
        data: { product }
      });

    } catch (error) {
      logger.error('Create product error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to create product'
      });
    }
  }

  /**
   * Get all products with filters
   * GET /api/products
   */
  async getProducts(req: Request, res: Response) {
    try {
      const {
        category,
        search,
        farmerId,
        minPrice,
        maxPrice,
        currency,
        page = 1,
        limit = 20,
        sortBy = 'createdAt',
        sortOrder = 'desc'
      } = req.query;

      const pageNum = Math.max(1, parseInt(String(page), 10) || 1);
      const limitNum = Math.min(100, Math.max(1, parseInt(String(limit), 10) || 20));
      const skip = (pageNum - 1) * limitNum;

      // Validate sortBy against allowlist
      const allowedSortFields = ['createdAt', 'price', 'name', 'stock', 'updatedAt'];
      const safeSortBy = allowedSortFields.includes(sortBy as string) ? (sortBy as string) : 'createdAt';
      const safeSortOrder = sortOrder === 'asc' ? 'asc' : 'desc';

      // Build where clause
      const where: Record<string, unknown> = {
        isActive: true
      };

      if (category) {
        where.category = category;
      }

      if (farmerId) {
        where.farmerId = farmerId;
      }

      if (currency) {
        where.currency = currency;
      }

      if (search) {
        where.OR = [
          { name: { contains: search as string, mode: 'insensitive' } },
          { description: { contains: search as string, mode: 'insensitive' } }
        ];
      }

      if (minPrice || maxPrice) {
        const priceFilter: Record<string, number> = {};
        if (minPrice) {
          const parsed = parseFloat(minPrice as string);
          if (!isNaN(parsed)) priceFilter.gte = parsed;
        }
        if (maxPrice) {
          const parsed = parseFloat(maxPrice as string);
          if (!isNaN(parsed)) priceFilter.lte = parsed;
        }
        if (Object.keys(priceFilter).length > 0) where.price = priceFilter;
      }

      // Get products
      const [products, total] = await Promise.all([
        prisma.product.findMany({
          where,
          include: {
            farmer: {
              select: {
                id: true,
                firstName: true,
                lastName: true
              }
            },
            reviews: {
              select: {
                rating: true
              }
            }
          },
          skip,
          take: limitNum,
          orderBy: {
            [safeSortBy]: safeSortOrder
          }
        }),
        prisma.product.count({ where })
      ]);

      // Calculate average rating for each product
      const productsWithRatings = products.map(product => {
        const avgRating = product.reviews.length > 0
          ? product.reviews.reduce((sum, r) => sum + r.rating, 0) / product.reviews.length
          : 0;

        const { reviews, ...productData } = product;

        return {
          ...productData,
          avgRating: Math.round(avgRating * 10) / 10,
          reviewCount: reviews.length
        };
      });

      res.json({
        success: true,
        data: {
          products: productsWithRatings,
          pagination: {
            page: pageNum,
            limit: limitNum,
            total,
            pages: Math.ceil(total / limitNum)
          }
        }
      });

    } catch (error) {
      logger.error('Get products error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to fetch products'
      });
    }
  }

  /**
   * Get single product
   * GET /api/products/:id
   */
  async getProduct(req: Request, res: Response) {
    try {
      const { id } = req.params;

      const product = await prisma.product.findUnique({
        where: { id },
        include: {
          farmer: {
            select: {
              id: true,
              firstName: true,
              lastName: true,
              email: true,
              phone: true
            }
          },
          reviews: {
            include: {
              user: {
                select: {
                  firstName: true,
                  lastName: true
                }
              }
            },
            orderBy: {
              createdAt: 'desc'
            }
          }
        }
      });

      if (!product) {
        return res.status(404).json({
          success: false,
          error: 'Product not found'
        });
      }

      // Calculate average rating
      const avgRating = product.reviews.length > 0
        ? product.reviews.reduce((sum, r) => sum + r.rating, 0) / product.reviews.length
        : 0;

      res.json({
        success: true,
        data: {
          product: {
            ...product,
            avgRating: Math.round(avgRating * 10) / 10,
            reviewCount: product.reviews.length
          }
        }
      });

    } catch (error) {
      logger.error('Get product error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to fetch product'
      });
    }
  }

  /**
   * Update product
   * PUT /api/products/:id
   */
  async updateProduct(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const farmerId = req.user?.userId;
      const updateData = req.body;

      // Check product exists and belongs to farmer
      const existingProduct = await prisma.product.findUnique({
        where: { id }
      });

      if (!existingProduct) {
        return res.status(404).json({
          success: false,
          error: 'Product not found'
        });
      }

      // Check ownership
      const user = await prisma.user.findUnique({
        where: { id: farmerId }
      });

      if (existingProduct.farmerId !== farmerId && user?.role !== 'ADMIN') {
        return res.status(403).json({
          success: false,
          error: 'Not authorized to update this product'
        });
      }

      // Validate numeric fields if provided
      if (updateData.price !== undefined) {
        const p = parseFloat(updateData.price);
        if (isNaN(p) || p <= 0) {
          return res.status(400).json({ success: false, error: 'Invalid price' });
        }
      }
      if (updateData.stock !== undefined) {
        const s = parseInt(updateData.stock, 10);
        if (isNaN(s) || s < 0) {
          return res.status(400).json({ success: false, error: 'Invalid stock' });
        }
      }

      // Update product
      const product = await prisma.product.update({
        where: { id },
        data: {
          ...(updateData.name && { name: updateData.name }),
          ...(updateData.description && { description: updateData.description }),
          ...(updateData.category && { category: updateData.category }),
          ...(updateData.price !== undefined && { price: parseFloat(updateData.price) }),
          ...(updateData.currency && { currency: updateData.currency }),
          ...(updateData.unit && { unit: updateData.unit }),
          ...(updateData.stock !== undefined && { stock: parseInt(updateData.stock, 10) }),
          ...(updateData.images && {
            images: Array.isArray(updateData.images)
              ? updateData.images.filter((img: unknown) => typeof img === 'string' && img.length < 2048).slice(0, 20)
              : []
          }),
          ...(updateData.isActive !== undefined && { isActive: updateData.isActive })
        },
        include: {
          farmer: {
            select: {
              id: true,
              firstName: true,
              lastName: true
            }
          }
        }
      });

      res.json({
        success: true,
        message: 'Product updated successfully',
        data: { product }
      });

    } catch (error) {
      logger.error('Update product error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to update product'
      });
    }
  }

  /**
   * Delete product
   * DELETE /api/products/:id
   */
  async deleteProduct(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const farmerId = req.user?.userId;

      // Check product exists and belongs to farmer
      const existingProduct = await prisma.product.findUnique({
        where: { id }
      });

      if (!existingProduct) {
        return res.status(404).json({
          success: false,
          error: 'Product not found'
        });
      }

      // Check ownership
      const user = await prisma.user.findUnique({
        where: { id: farmerId }
      });

      if (existingProduct.farmerId !== farmerId && user?.role !== 'ADMIN') {
        return res.status(403).json({
          success: false,
          error: 'Not authorized to delete this product'
        });
      }

      // Soft delete by setting isActive to false
      await prisma.product.update({
        where: { id },
        data: { isActive: false }
      });

      res.json({
        success: true,
        message: 'Product deleted successfully'
      });

    } catch (error) {
      logger.error('Delete product error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to delete product'
      });
    }
  }

  /**
   * Add product review
   * POST /api/products/:id/reviews
   */
  async addReview(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const userId = req.user?.userId;
      const { rating, comment } = req.body;

      const parsedRating = parseInt(rating, 10);
      if (!rating || isNaN(parsedRating) || parsedRating < 1 || parsedRating > 5) {
        return res.status(400).json({
          success: false,
          error: 'Rating must be an integer between 1 and 5'
        });
      }

      if (comment && typeof comment === 'string' && comment.length > 2000) {
        return res.status(400).json({
          success: false,
          error: 'Comment must be under 2000 characters'
        });
      }

      // Check if user already reviewed
      const existingReview = await prisma.review.findUnique({
        where: {
          productId_userId: {
            productId: id,
            userId: userId!
          }
        }
      });

      if (existingReview) {
        return res.status(409).json({
          success: false,
          error: 'You have already reviewed this product'
        });
      }

      // Create review
      const review = await prisma.review.create({
        data: {
          productId: id,
          userId: userId!,
          rating: parsedRating,
          comment: comment ? String(comment).trim() : null,
          isVerified: false
        },
        include: {
          user: {
            select: {
              firstName: true,
              lastName: true
            }
          }
        }
      });

      res.status(201).json({
        success: true,
        message: 'Review added successfully',
        data: { review }
      });

    } catch (error) {
      logger.error('Add review error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to add review'
      });
    }
  }
}

export const productController = new ProductController();
