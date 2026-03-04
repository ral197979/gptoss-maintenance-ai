// Cloud Storage Service - Multi-provider support
import AWS from 'aws-sdk';
import { v2 as cloudinary } from 'cloudinary';
import sharp from 'sharp';
import fs from 'fs';
import path from 'path';
import { promisify } from 'util';
import logger from '../utils/logger';

const writeFile = promisify(fs.writeFile);
const unlink = promisify(fs.unlink);
const mkdir = promisify(fs.mkdir);

interface UploadOptions {
  folder?: string;
  maxWidth?: number;
  maxHeight?: number;
  quality?: number;
  format?: 'jpeg' | 'png' | 'webp';
}

interface UploadResult {
  url: string;
  publicId?: string;
  key?: string;
  size: number;
  format: string;
  width?: number;
  height?: number;
}

type StorageProvider = 'local' | 's3' | 'cloudinary';

class CloudStorageService {
  private provider: StorageProvider;
  private s3: AWS.S3 | null = null;
  private localStoragePath: string = './uploads';

  constructor() {
    this.provider = (process.env.STORAGE_PROVIDER as StorageProvider) || 'local';
    this.initializeProvider();
  }

  /**
   * Initialize storage provider
   */
  private initializeProvider(): void {
    switch (this.provider) {
      case 's3':
        this.initializeS3();
        break;
      case 'cloudinary':
        this.initializeCloudinary();
        break;
      case 'local':
        this.initializeLocalStorage();
        break;
    }
    
    logger.info(`Storage provider initialized: ${this.provider}`);
  }

  /**
   * Initialize AWS S3
   */
  private initializeS3(): void {
    if (!process.env.AWS_ACCESS_KEY_ID || !process.env.AWS_SECRET_ACCESS_KEY) {
      logger.warn('AWS credentials not found. Falling back to local storage.');
      this.provider = 'local';
      this.initializeLocalStorage();
      return;
    }

    this.s3 = new AWS.S3({
      accessKeyId: process.env.AWS_ACCESS_KEY_ID,
      secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY,
      region: process.env.AWS_REGION || 'us-east-1',
    });
  }

  /**
   * Initialize Cloudinary
   */
  private initializeCloudinary(): void {
    if (!process.env.CLOUDINARY_CLOUD_NAME || !process.env.CLOUDINARY_API_KEY) {
      logger.warn('Cloudinary credentials not found. Falling back to local storage.');
      this.provider = 'local';
      this.initializeLocalStorage();
      return;
    }

    cloudinary.config({
      cloud_name: process.env.CLOUDINARY_CLOUD_NAME,
      api_key: process.env.CLOUDINARY_API_KEY,
      api_secret: process.env.CLOUDINARY_API_SECRET,
    });
  }

  /**
   * Initialize local storage
   */
  private initializeLocalStorage(): void {
    this.localStoragePath = process.env.LOCAL_STORAGE_PATH || './uploads';
    
    // Create uploads directory if it doesn't exist
    if (!fs.existsSync(this.localStoragePath)) {
      fs.mkdirSync(this.localStoragePath, { recursive: true });
    }
  }

  /**
   * Upload file with automatic provider selection
   */
  async upload(
    file: Buffer | string,
    filename: string,
    options: UploadOptions = {}
  ): Promise<UploadResult> {
    // Process image if needed
    let processedBuffer: Buffer;
    
    if (typeof file === 'string') {
      processedBuffer = fs.readFileSync(file);
    } else {
      processedBuffer = file;
    }

    // Optimize image
    processedBuffer = await this.optimizeImage(processedBuffer, options);

    switch (this.provider) {
      case 's3':
        return await this.uploadToS3(processedBuffer, filename, options);
      case 'cloudinary':
        return await this.uploadToCloudinary(processedBuffer, filename, options);
      case 'local':
      default:
        return await this.uploadToLocal(processedBuffer, filename, options);
    }
  }

  /**
   * Upload to AWS S3
   */
  private async uploadToS3(
    buffer: Buffer,
    filename: string,
    options: UploadOptions
  ): Promise<UploadResult> {
    if (!this.s3) {
      throw new Error('S3 not initialized');
    }

    const bucketName = process.env.AWS_S3_BUCKET!;
    const key = options.folder ? `${options.folder}/${filename}` : filename;

    const params: AWS.S3.PutObjectRequest = {
      Bucket: bucketName,
      Key: key,
      Body: buffer,
      ContentType: this.getContentType(filename),
      ACL: 'public-read',
    };

    const result = await this.s3.upload(params).promise();

    return {
      url: result.Location,
      key: result.Key,
      size: buffer.length,
      format: path.extname(filename).slice(1),
    };
  }

  /**
   * Upload to Cloudinary
   */
  private async uploadToCloudinary(
    buffer: Buffer,
    filename: string,
    options: UploadOptions
  ): Promise<UploadResult> {
    return new Promise((resolve, reject) => {
      const uploadOptions: Record<string, string> = {
        folder: options.folder || 'farmconnect',
        public_id: path.parse(filename).name,
        resource_type: 'auto',
      };

      cloudinary.uploader
        .upload_stream(uploadOptions, (error, result) => {
          if (error) {
            reject(error);
          } else if (result) {
            resolve({
              url: result.secure_url,
              publicId: result.public_id,
              size: result.bytes,
              format: result.format,
              width: result.width,
              height: result.height,
            });
          }
        })
        .end(buffer);
    });
  }

  /**
   * Upload to local storage
   */
  private async uploadToLocal(
    buffer: Buffer,
    filename: string,
    options: UploadOptions
  ): Promise<UploadResult> {
    const folder = options.folder || 'general';
    const folderPath = path.join(this.localStoragePath, folder);

    // Create folder if it doesn't exist
    if (!fs.existsSync(folderPath)) {
      await mkdir(folderPath, { recursive: true });
    }

    const timestamp = Date.now();
    const uniqueFilename = `${timestamp}-${filename}`;
    const filePath = path.join(folderPath, uniqueFilename);

    await writeFile(filePath, buffer);

    const baseUrl = process.env.BASE_URL || 'http://localhost:4000';
    const url = `${baseUrl}/uploads/${folder}/${uniqueFilename}`;

    return {
      url,
      key: `${folder}/${uniqueFilename}`,
      size: buffer.length,
      format: path.extname(filename).slice(1),
    };
  }

  /**
   * Delete file
   */
  async delete(keyOrPublicId: string): Promise<boolean> {
    try {
      switch (this.provider) {
        case 's3':
          return await this.deleteFromS3(keyOrPublicId);
        case 'cloudinary':
          return await this.deleteFromCloudinary(keyOrPublicId);
        case 'local':
        default:
          return await this.deleteFromLocal(keyOrPublicId);
      }
    } catch (error) {
      logger.error('Error deleting file:', error);
      return false;
    }
  }

  /**
   * Delete from S3
   */
  private async deleteFromS3(key: string): Promise<boolean> {
    if (!this.s3) {
      return false;
    }

    const params: AWS.S3.DeleteObjectRequest = {
      Bucket: process.env.AWS_S3_BUCKET!,
      Key: key,
    };

    await this.s3.deleteObject(params).promise();
    return true;
  }

  /**
   * Delete from Cloudinary
   */
  private async deleteFromCloudinary(publicId: string): Promise<boolean> {
    const result = await cloudinary.uploader.destroy(publicId);
    return result.result === 'ok';
  }

  /**
   * Delete from local storage
   */
  private async deleteFromLocal(key: string): Promise<boolean> {
    const filePath = path.join(this.localStoragePath, key);
    
    if (fs.existsSync(filePath)) {
      await unlink(filePath);
      return true;
    }
    
    return false;
  }

  /**
   * Optimize image
   */
  private async optimizeImage(buffer: Buffer, options: UploadOptions): Promise<Buffer> {
    let image = sharp(buffer);

    // Resize if dimensions specified
    if (options.maxWidth || options.maxHeight) {
      image = image.resize(options.maxWidth, options.maxHeight, {
        fit: 'inside',
        withoutEnlargement: true,
      });
    }

    // Convert format if specified
    const format = options.format || 'jpeg';
    const quality = options.quality || 80;

    switch (format) {
      case 'jpeg':
        image = image.jpeg({ quality, mozjpeg: true });
        break;
      case 'png':
        image = image.png({ quality, compressionLevel: 9 });
        break;
      case 'webp':
        image = image.webp({ quality });
        break;
    }

    return await image.toBuffer();
  }

  /**
   * Generate thumbnail
   */
  async generateThumbnail(
    file: Buffer | string,
    filename: string,
    size: number = 300
  ): Promise<UploadResult> {
    return await this.upload(file, `thumb-${filename}`, {
      folder: 'thumbnails',
      maxWidth: size,
      maxHeight: size,
      quality: 70,
    });
  }

  /**
   * Upload multiple files
   */
  async uploadMultiple(
    files: Array<{ buffer: Buffer; filename: string }>,
    options: UploadOptions = {}
  ): Promise<UploadResult[]> {
    const uploadPromises = files.map((file) =>
      this.upload(file.buffer, file.filename, options)
    );

    return await Promise.all(uploadPromises);
  }

  /**
   * Get signed URL (for S3 private files)
   */
  async getSignedUrl(key: string, expiresIn: number = 3600): Promise<string> {
    if (this.provider !== 's3' || !this.s3) {
      throw new Error('Signed URLs only available for S3');
    }

    const params: AWS.S3.GetObjectRequest = {
      Bucket: process.env.AWS_S3_BUCKET!,
      Key: key,
      Expires: expiresIn,
    };

    return this.s3.getSignedUrlPromise('getObject', params);
  }

  /**
   * Get content type from filename
   */
  private getContentType(filename: string): string {
    const ext = path.extname(filename).toLowerCase();
    const contentTypes: { [key: string]: string } = {
      '.jpg': 'image/jpeg',
      '.jpeg': 'image/jpeg',
      '.png': 'image/png',
      '.gif': 'image/gif',
      '.webp': 'image/webp',
      '.pdf': 'application/pdf',
      '.doc': 'application/msword',
      '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      '.xls': 'application/vnd.ms-excel',
      '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    };

    return contentTypes[ext] || 'application/octet-stream';
  }

  /**
   * Get current provider
   */
  getProvider(): StorageProvider {
    return this.provider;
  }

  /**
   * Check if file exists
   */
  async exists(keyOrPublicId: string): Promise<boolean> {
    try {
      switch (this.provider) {
        case 's3':
          if (!this.s3) return false;
          await this.s3.headObject({
            Bucket: process.env.AWS_S3_BUCKET!,
            Key: keyOrPublicId,
          }).promise();
          return true;
        case 'cloudinary':
          const result = await cloudinary.api.resource(keyOrPublicId);
          return !!result;
        case 'local':
        default:
          const filePath = path.join(this.localStoragePath, keyOrPublicId);
          return fs.existsSync(filePath);
      }
    } catch (error) {
      return false;
    }
  }
}

export default new CloudStorageService();
