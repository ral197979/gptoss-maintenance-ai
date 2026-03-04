import { Router } from 'express';
import { body } from 'express-validator';
import { authenticate, authorize } from '../middleware/auth.middleware';
import { validate } from '../middleware/validate.middleware';
import { productController } from '../controllers/product.controller';

const router = Router();

// GET /api/products - List all products (public)
router.get('/', productController.getProducts.bind(productController));

// GET /api/products/:id - Get product by ID (public)
router.get('/:id', productController.getProduct.bind(productController));

// POST /api/products/:id/reviews - Add review (authenticated)
router.post('/:id/reviews', 
  authenticate,
  productController.addReview.bind(productController)
);

// POST /api/products - Create product (farmer/supplier only)
router.post('/', 
  authenticate, 
  authorize('FARMER', 'SUPPLIER', 'ADMIN'),
  productController.createProduct.bind(productController)
);

// PUT /api/products/:id - Update product (farmer/supplier only)
router.put('/:id', 
  authenticate, 
  authorize('FARMER', 'SUPPLIER', 'ADMIN'),
  productController.updateProduct.bind(productController)
);

// DELETE /api/products/:id - Delete product (farmer/supplier only)
router.delete('/:id', 
  authenticate, 
  authorize('FARMER', 'SUPPLIER', 'ADMIN'),
  productController.deleteProduct.bind(productController)
);

export default router;
