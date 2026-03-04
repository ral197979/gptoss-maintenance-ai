import { Request } from 'express';
import { S3Client, PutObjectCommand, DeleteObjectCommand, GetObjectCommand } from '@aws-sdk/client-s3';
import { getSignedUrl } from '@aws-sdk/s3-request-presigner';
import multer from 'multer';
import { v4 as uuidv4 } from 'uuid';
import path from 'path';
import fs from 'fs';
import sharp from 'sharp';

interface UploadOptions {
  folder?: string;
  maxSize?: number;
  allowedTypes?: string[];
  resize?: { width: number; height: number };
}

interface UploadResult {
  url: string;
  key: string;
  filename: string;
  size: number;
  mimetype: string;
}

class UploadService {
  private s3Client: S3Client;
  private bucketName: string;
  private useS3: boolean;

  constructor() {
    this.bucketName = process.env.AWS_S3_BUCKET || '';
    this.useS3 = process.env.USE_S3 === 'true' && !!process.env.AWS_ACCESS_KEY_ID;

    if (this.useS3) {
      this.s3Client = new S3Client({
        region: process.env.AWS_REGION || 'us-east-1',
        credentials: {
          accessKeyId: process.env.AWS_ACCESS_KEY_ID || '',
          secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY || '',
        },
      });
    }
  }

  /**
   * Configure multer for file uploads
   */
  configureMulter(options: UploadOptions = {}) {
    const storage = multer.diskStorage({
      destination: (req, file, cb) => {
        const uploadDir = path.join(__dirname, '../../uploads/temp');
        if (!fs.existsSync(uploadDir)) {
          fs.mkdirSync(uploadDir, { recursive: true });
        }
        cb(null, uploadDir);
      },
      filename: (req, file, cb) => {
        const uniqueName = `${uuidv4()}${path.extname(file.originalname)}`;
        cb(null, uniqueName);
      },
    });

    const fileFilter = (_req: Request, file: Express.Multer.File, cb: (error: Error | null, acceptFile: boolean) => void) => {
      const allowedTypes = options.allowedTypes || [
        'image/jpeg',
        'image/jpg',
        'image/png',
        'image/gif',
        'image/webp',
        'application/pdf',
      ];

      if (allowedTypes.includes(file.mimetype)) {
        cb(null, true);
      } else {
        cb(new Error(`File type ${file.mimetype} not allowed`), false);
      }
    };

    return multer({
      storage,
      fileFilter,
      limits: {
        fileSize: options.maxSize || 5 * 1024 * 1024, // 5MB default
      },
    });
  }

  /**
   * Upload single file
   */
  async uploadFile(
    file: Express.Multer.File,
    options: UploadOptions = {}
  ): Promise<UploadResult> {
    try {
      let processedFilePath = file.path;

      // Resize image if options provided
      if (options.resize && file.mimetype.startsWith('image/')) {
        const resizedPath = `${file.path}_resized`;
        await sharp(file.path)
          .resize(options.resize.width, options.resize.height, {
            fit: 'inside',
            withoutEnlargement: true,
          })
          .toFile(resizedPath);
        
        // Replace original with resized
        fs.unlinkSync(file.path);
        fs.renameSync(resizedPath, file.path);
      }

      if (this.useS3) {
        return await this.uploadToS3(file, options);
      } else {
        return await this.uploadToLocal(file, options);
      }
    } catch (error) {
      // Clean up temp file
      if (fs.existsSync(file.path)) {
        fs.unlinkSync(file.path);
      }
      throw error;
    }
  }

  /**
   * Upload to AWS S3
   */
  private async uploadToS3(
    file: Express.Multer.File,
    options: UploadOptions
  ): Promise<UploadResult> {
    const folder = options.folder || 'uploads';
    const key = `${folder}/${uuidv4()}${path.extname(file.originalname)}`;

    const fileBuffer = fs.readFileSync(file.path);

    const command = new PutObjectCommand({
      Bucket: this.bucketName,
      Key: key,
      Body: fileBuffer,
      ContentType: file.mimetype,
      ACL: 'public-read',
    });

    await this.s3Client.send(command);

    // Clean up temp file
    fs.unlinkSync(file.path);

    const url = `https://${this.bucketName}.s3.${process.env.AWS_REGION || 'us-east-1'}.amazonaws.com/${key}`;

    return {
      url,
      key,
      filename: file.originalname,
      size: file.size,
      mimetype: file.mimetype,
    };
  }

  /**
   * Upload to local storage (fallback)
   */
  private async uploadToLocal(
    file: Express.Multer.File,
    options: UploadOptions
  ): Promise<UploadResult> {
    const folder = options.folder || 'uploads';
    const uploadDir = path.join(__dirname, `../../uploads/${folder}`);

    if (!fs.existsSync(uploadDir)) {
      fs.mkdirSync(uploadDir, { recursive: true });
    }

    const filename = `${uuidv4()}${path.extname(file.originalname)}`;
    const destinationPath = path.join(uploadDir, filename);

    // Move file from temp to permanent location
    fs.renameSync(file.path, destinationPath);

    const url = `${process.env.BACKEND_URL || 'http://localhost:4000'}/uploads/${folder}/${filename}`;

    return {
      url,
      key: `${folder}/${filename}`,
      filename: file.originalname,
      size: file.size,
      mimetype: file.mimetype,
    };
  }

  /**
   * Upload multiple files
   */
  async uploadFiles(
    files: Express.Multer.File[],
    options: UploadOptions = {}
  ): Promise<UploadResult[]> {
    const results = await Promise.all(
      files.map((file) => this.uploadFile(file, options))
    );
    return results;
  }

  /**
   * Delete file from S3
   */
  async deleteFile(key: string): Promise<void> {
    if (this.useS3) {
      const command = new DeleteObjectCommand({
        Bucket: this.bucketName,
        Key: key,
      });
      await this.s3Client.send(command);
    } else {
      // Delete from local storage
      const filePath = path.join(__dirname, '../../', key);
      if (fs.existsSync(filePath)) {
        fs.unlinkSync(filePath);
      }
    }
  }

  /**
   * Generate presigned URL for private files
   */
  async getSignedUrl(key: string, expiresIn: number = 3600): Promise<string> {
    if (!this.useS3) {
      // For local storage, return direct URL
      return `${process.env.BACKEND_URL || 'http://localhost:4000'}/${key}`;
    }

    const command = new GetObjectCommand({
      Bucket: this.bucketName,
      Key: key,
    });

    return await getSignedUrl(this.s3Client, command, { expiresIn });
  }

  /**
   * Delete multiple files
   */
  async deleteFiles(keys: string[]): Promise<void> {
    await Promise.all(keys.map((key) => this.deleteFile(key)));
  }
}

export default new UploadService();
