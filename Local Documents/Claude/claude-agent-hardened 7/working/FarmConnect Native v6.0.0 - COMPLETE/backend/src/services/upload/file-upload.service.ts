import multer from 'multer';
import path from 'path';
import fs from 'fs/promises';
import sharp from 'sharp';
import { v4 as uuidv4 } from 'uuid';
import logger from '../../utils/logger';

// Cloud storage imports (optional - enable when needed)
// import AWS from 'aws-sdk';
// import { Storage } from '@google-cloud/storage';

export interface UploadedFile {
  id: string;
  originalName: string;
  filename: string;
  path: string;
  url: string;
  mimetype: string;
  size: number;
  width?: number;
  height?: number;
}

export class FileUploadService {
  private uploadDir: string;
  private maxFileSize: number;
  private allowedMimeTypes: string[];
  private storageType: 'local' | 's3' | 'gcs';

  constructor() {
    this.uploadDir = path.join(process.cwd(), 'uploads');
    this.maxFileSize = 10 * 1024 * 1024; // 10MB
    this.allowedMimeTypes = [
      'image/jpeg',
      'image/jpg',
      'image/png',
      'image/webp',
      'image/gif',
      'application/pdf',
      'application/msword',
      'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      'application/vnd.ms-excel',
      'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    ];
    this.storageType = (process.env.STORAGE_TYPE as 'local' | 's3' | 'gcs') || 'local';
    
    this.initializeStorage();
  }

  /**
   * Initialize storage directories
   */
  private async initializeStorage() {
    if (this.storageType === 'local') {
      const dirs = [
        this.uploadDir,
        path.join(this.uploadDir, 'products'),
        path.join(this.uploadDir, 'profiles'),
        path.join(this.uploadDir, 'documents'),
        path.join(this.uploadDir, 'temp')
      ];

      for (const dir of dirs) {
        try {
          await fs.access(dir);
        } catch {
          await fs.mkdir(dir, { recursive: true });
        }
      }
    }
  }

  /**
   * Configure multer for file upload
   */
  getMulterConfig(category: 'products' | 'profiles' | 'documents' = 'products') {
    const storage = multer.diskStorage({
      destination: async (req, file, cb) => {
        const uploadPath = path.join(this.uploadDir, category);
        cb(null, uploadPath);
      },
      filename: (req, file, cb) => {
        const uniqueName = `${uuidv4()}${path.extname(file.originalname)}`;
        cb(null, uniqueName);
      }
    });

    return multer({
      storage,
      limits: {
        fileSize: this.maxFileSize
      },
      fileFilter: (req, file, cb) => {
        if (this.allowedMimeTypes.includes(file.mimetype)) {
          cb(null, true);
        } else {
          cb(new Error(`File type not allowed: ${file.mimetype}`));
        }
      }
    });
  }

  /**
   * Process uploaded image (resize, optimize)
   */
  async processImage(
    filePath: string,
    options: {
      width?: number;
      height?: number;
      quality?: number;
      format?: 'jpeg' | 'png' | 'webp';
    } = {}
  ): Promise<{ path: string; width: number; height: number }> {
    const {
      width = 1200,
      height,
      quality = 85,
      format = 'webp'
    } = options;

    const outputPath = filePath.replace(
      path.extname(filePath),
      `.${format}`
    );

    let processor = sharp(filePath);

    // Resize if dimensions provided
    if (width || height) {
      processor = processor.resize(width, height, {
        fit: 'inside',
        withoutEnlargement: true
      });
    }

    // Set format and quality
    if (format === 'jpeg') {
      processor = processor.jpeg({ quality });
    } else if (format === 'png') {
      processor = processor.png({ quality });
    } else if (format === 'webp') {
      processor = processor.webp({ quality });
    }

    await processor.toFile(outputPath);

    // Get metadata
    const metadata = await sharp(outputPath).metadata();

    // Delete original if different from output
    if (outputPath !== filePath) {
      await fs.unlink(filePath);
    }

    return {
      path: outputPath,
      width: metadata.width || 0,
      height: metadata.height || 0
    };
  }

  /**
   * Generate multiple image sizes
   */
  async generateImageVariants(
    filePath: string,
    variants: { name: string; width: number; height?: number }[] = [
      { name: 'thumbnail', width: 150, height: 150 },
      { name: 'small', width: 400 },
      { name: 'medium', width: 800 },
      { name: 'large', width: 1200 }
    ]
  ): Promise<Record<string, string>> {
    const results: Record<string, string> = {};
    const dir = path.dirname(filePath);
    const basename = path.basename(filePath, path.extname(filePath));

    for (const variant of variants) {
      const outputPath = path.join(dir, `${basename}-${variant.name}.webp`);
      
      let processor = sharp(filePath).resize(variant.width, variant.height, {
        fit: variant.height ? 'cover' : 'inside',
        withoutEnlargement: true
      });

      await processor.webp({ quality: 85 }).toFile(outputPath);
      results[variant.name] = outputPath;
    }

    // Keep original
    results.original = filePath;

    return results;
  }

  /**
   * Upload to AWS S3 (when configured)
   */
  async uploadToS3(
    filePath: string,
    key: string
  ): Promise<string> {
    if (!process.env.AWS_ACCESS_KEY_ID) {
      throw new Error('AWS credentials not configured');
    }

    // Uncomment when AWS is configured
    /*
    const s3 = new AWS.S3({
      accessKeyId: process.env.AWS_ACCESS_KEY_ID,
      secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY,
      region: process.env.AWS_REGION
    });

    const fileContent = await fs.readFile(filePath);
    
    const params = {
      Bucket: process.env.AWS_S3_BUCKET!,
      Key: key,
      Body: fileContent,
      ACL: 'public-read',
      ContentType: this.getMimeType(filePath)
    };

    const result = await s3.upload(params).promise();
    
    // Delete local file after upload
    await fs.unlink(filePath);
    
    return result.Location;
    */

    // Return local URL for now
    return `/uploads/${key}`;
  }

  /**
   * Upload to Google Cloud Storage (when configured)
   */
  async uploadToGCS(
    filePath: string,
    destination: string
  ): Promise<string> {
    if (!process.env.GCS_PROJECT_ID) {
      throw new Error('GCS credentials not configured');
    }

    // Uncomment when GCS is configured
    /*
    const storage = new Storage({
      projectId: process.env.GCS_PROJECT_ID,
      keyFilename: process.env.GCS_KEY_FILE
    });

    const bucket = storage.bucket(process.env.GCS_BUCKET!);
    await bucket.upload(filePath, {
      destination,
      metadata: {
        cacheControl: 'public, max-age=31536000'
      }
    });

    // Delete local file after upload
    await fs.unlink(filePath);

    // Make file public
    await bucket.file(destination).makePublic();

    return `https://storage.googleapis.com/${process.env.GCS_BUCKET}/${destination}`;
    */

    // Return local URL for now
    return `/uploads/${destination}`;
  }

  /**
   * Delete file
   */
  async deleteFile(filePath: string): Promise<void> {
    if (this.storageType === 'local') {
      try {
        await fs.unlink(filePath);
      } catch (error) {
        logger.error('File deletion error:', error);
      }
    } else if (this.storageType === 's3') {
      // Delete from S3
      /*
      const s3 = new AWS.S3(...);
      await s3.deleteObject({
        Bucket: process.env.AWS_S3_BUCKET!,
        Key: this.getS3KeyFromPath(filePath)
      }).promise();
      */
    } else if (this.storageType === 'gcs') {
      // Delete from GCS
      /*
      const storage = new Storage(...);
      await storage.bucket(process.env.GCS_BUCKET!).file(filePath).delete();
      */
    }
  }

  /**
   * Get file URL
   */
  getFileUrl(filename: string, category: string = 'products'): string {
    if (this.storageType === 'local') {
      return `/uploads/${category}/${filename}`;
    } else if (this.storageType === 's3') {
      return `https://${process.env.AWS_S3_BUCKET}.s3.${process.env.AWS_REGION}.amazonaws.com/${category}/${filename}`;
    } else if (this.storageType === 'gcs') {
      return `https://storage.googleapis.com/${process.env.GCS_BUCKET}/${category}/${filename}`;
    }
    return '';
  }

  /**
   * Validate file
   */
  validateFile(file: Express.Multer.File): { valid: boolean; error?: string } {
    if (!this.allowedMimeTypes.includes(file.mimetype)) {
      return {
        valid: false,
        error: 'File type not allowed'
      };
    }

    if (file.size > this.maxFileSize) {
      return {
        valid: false,
        error: `File size exceeds ${this.maxFileSize / 1024 / 1024}MB limit`
      };
    }

    return { valid: true };
  }

  /**
   * Get MIME type from file path
   */
  private getMimeType(filePath: string): string {
    const ext = path.extname(filePath).toLowerCase();
    const mimeTypes: Record<string, string> = {
      '.jpg': 'image/jpeg',
      '.jpeg': 'image/jpeg',
      '.png': 'image/png',
      '.webp': 'image/webp',
      '.gif': 'image/gif',
      '.pdf': 'application/pdf'
    };
    return mimeTypes[ext] || 'application/octet-stream';
  }

  /**
   * Clean up old temporary files
   */
  async cleanupTempFiles(maxAge: number = 24 * 60 * 60 * 1000): Promise<void> {
    const tempDir = path.join(this.uploadDir, 'temp');
    
    try {
      const files = await fs.readdir(tempDir);
      const now = Date.now();

      for (const file of files) {
        const filePath = path.join(tempDir, file);
        const stats = await fs.stat(filePath);
        
        if (now - stats.mtimeMs > maxAge) {
          await fs.unlink(filePath);
        }
      }
    } catch (error) {
      logger.error('Temp file cleanup error:', error);
    }
  }
}

export const fileUploadService = new FileUploadService();
