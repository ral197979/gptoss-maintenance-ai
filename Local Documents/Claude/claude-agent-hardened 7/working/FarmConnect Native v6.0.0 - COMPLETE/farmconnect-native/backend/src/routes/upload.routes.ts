import { Router } from 'express';
import { uploadController } from '../controllers/upload.controller';
import { authenticate } from '../middleware/auth.middleware';
import uploadService from '../services/upload.service';

const router = Router();

// Configure multer
const imageUpload = uploadService.configureMulter({
  allowedTypes: ['image/jpeg', 'image/jpg', 'image/png', 'image/gif', 'image/webp'],
  maxSize: 5 * 1024 * 1024, // 5MB
});

const documentUpload = uploadService.configureMulter({
  allowedTypes: ['application/pdf', 'image/jpeg', 'image/png'],
  maxSize: 10 * 1024 * 1024, // 10MB
});

// Upload single image
router.post(
  '/image',
  authenticate,
  imageUpload.single('image'),
  uploadController.uploadImage
);

// Upload multiple images
router.post(
  '/images',
  authenticate,
  imageUpload.array('images', 10),
  uploadController.uploadImages
);

// Upload document
router.post(
  '/document',
  authenticate,
  documentUpload.single('document'),
  uploadController.uploadDocument
);

// Delete file
router.delete('/file', authenticate, uploadController.deleteFile);

// Get signed URL
router.get('/signed-url', authenticate, uploadController.getSignedUrl);

export default router;
