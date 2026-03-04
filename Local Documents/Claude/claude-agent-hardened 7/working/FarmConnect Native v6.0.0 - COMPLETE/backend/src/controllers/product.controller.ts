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
          price: parseFloat(price),
          currency: currency || 'USD',
          unit,
          stock: parseInt(stock),
          images: images || [],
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
      logger.error('Create product error');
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

      const skip = (Number(page) - 1) * Number(limit);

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
        where.price = {};
        if (minPrice) where.price.gte = parseFloat(minPrice as string);
        if (maxPrice) where.price.lte = parseFloat(maxPrice as string);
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
          take: Number(limit),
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
            page: Number(page),
            limit: Number(limit),
            total,
            pages: Math.ceil(total / Number(limit))
          }
        }
      });

    } catch (error) {
      logger.error('Get products error');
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
      logger.error('Get product error');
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
          ...(updateData.stock !== undefined && { stock: parseInt(updateData.stock) }),
          ...(updateData.images && { images: updateData.images }),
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
      logger.error('Update product error');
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
      logger.error('Delete product error');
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

      if (!rating || rating < 1 || rating > 5) {
        return res.status(400).json({
          success: false,
          error: 'Rating must be between 1 and 5'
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
          rating,
          comment: comment || null,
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
      logger.error('Add review error');
      res.status(500).json({
        success: false,
        error: 'Failed to add review'
      });
    }
  }
}

export const productController = new ProductController();
