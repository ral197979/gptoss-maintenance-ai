import { Request, Response } from 'express';
import { AuthRequest } from '../middleware/auth.middleware';
import uploadService from '../services/upload.service';
import prisma from '../lib/prisma';
import logger from '../utils/logger';

export const uploadController = {
  /**
   * Upload single image
   */
  uploadImage: async (req: Request, res: Response) => {
    try {
      if (!req.file) {
        return res.status(400).json({ error: 'No file uploaded' });
      }

      const result = await uploadService.uploadFile(req.file, {
        folder: 'images',
        resize: { width: 1200, height: 1200 },
      });

      res.json({
        success: true,
        data: result,
      });
    } catch (error) {
      logger.error('Upload image failed:', error);
      res.status(500).json({ error: 'File operation failed' });
    }
  },

  /**
   * Upload multiple images
   */
  uploadImages: async (req: Request, res: Response) => {
    try {
      if (!req.files || !Array.isArray(req.files) || req.files.length === 0) {
        return res.status(400).json({ error: 'No files uploaded' });
      }

      const results = await uploadService.uploadFiles(req.files, {
        folder: 'images',
        resize: { width: 1200, height: 1200 },
      });

      res.json({
        success: true,
        data: results,
      });
    } catch (error) {
      logger.error('Upload images failed:', error);
      res.status(500).json({ error: 'File operation failed' });
    }
  },

  /**
   * Upload document
   */
  uploadDocument: async (req: Request, res: Response) => {
    try {
      if (!req.file) {
        return res.status(400).json({ error: 'No file uploaded' });
      }

      const result = await uploadService.uploadFile(req.file, {
        folder: 'documents',
        allowedTypes: ['application/pdf', 'image/jpeg', 'image/png'],
        maxSize: 10 * 1024 * 1024, // 10MB
      });

      res.json({
        success: true,
        data: result,
      });
    } catch (error) {
      logger.error('Upload document failed:', error);
      res.status(500).json({ error: 'File operation failed' });
    }
  },

  /**
   * Delete file
   */
  deleteFile: async (req: Request, res: Response) => {
    try {
      const authReq = req as AuthRequest;
      const { key } = req.body;

      if (!key) {
        return res.status(400).json({ error: 'File key required' });
      }

      // Verify the requesting user owns the file (check if key belongs to their products/profile)
      const userId = authReq.user?.userId;
      const role = authReq.user?.role;
      if (role !== 'ADMIN') {
        // Check if file key is associated with user's products or profile
        const ownsFile = await prisma.product.findFirst({
          where: { farmerId: userId, images: { has: key } },
          select: { id: true },
        });
        if (!ownsFile) {
          return res.status(403).json({ error: 'Not authorized to delete this file' });
        }
      }

      await uploadService.deleteFile(key);

      res.json({
        success: true,
        message: 'File deleted successfully',
      });
    } catch (error) {
      logger.error('Delete file failed:', error);
      res.status(500).json({ error: 'File operation failed' });
    }
  },

  /**
   * Get signed URL for private file
   */
  getSignedUrl: async (req: Request, res: Response) => {
    try {
      const { key } = req.query;

      if (!key || typeof key !== 'string') {
        return res.status(400).json({ error: 'File key required' });
      }

      const url = await uploadService.getSignedUrl(key);

      res.json({
        success: true,
        url,
      });
    } catch (error) {
      logger.error('Get signed URL failed:', error);
      res.status(500).json({ error: 'File operation failed' });
    }
  },
};
