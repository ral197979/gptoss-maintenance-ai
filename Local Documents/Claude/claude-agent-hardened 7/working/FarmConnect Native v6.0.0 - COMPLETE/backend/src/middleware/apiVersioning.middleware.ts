import { Request, Response, NextFunction, RequestHandler } from 'express';
import { logger } from '../utils/logger';

export type ApiVersion = 'v1' | 'v2';

interface VersionedRequest extends Request {
  apiVersion?: ApiVersion;
}

interface VersionedRoute {
  [version: string]: RequestHandler;
}

/**
 * API Versioning Middleware
 * Supports version detection from:
 * 1. Header: Accept: application/vnd.farmconnect.v1+json
 * 2. Query parameter: ?api_version=v1
 * 3. Path: /api/v1/products
 */
export class ApiVersioning {
  private defaultVersion: ApiVersion = 'v1';

  constructor(defaultVersion: ApiVersion = 'v1') {
    this.defaultVersion = defaultVersion;
  }

  /**
   * Extract version from request
   */
  private extractVersion(req: Request): ApiVersion {
    // Check header first (recommended)
    const acceptHeader = req.get('Accept');
    if (acceptHeader) {
      const versionMatch = acceptHeader.match(/application\/vnd\.farmconnect\.(v\d+)\+json/);
      if (versionMatch && versionMatch[1]) {
        return versionMatch[1] as ApiVersion;
      }
    }

    // Check query parameter
    if (req.query.api_version) {
      return req.query.api_version as ApiVersion;
    }

    // Check path (e.g., /api/v1/products)
    const pathVersion = req.path.match(/^\/api\/(v\d+)\//);
    if (pathVersion && pathVersion[1]) {
      return pathVersion[1] as ApiVersion;
    }

    // Return default version
    return this.defaultVersion;
  }

  /**
   * Middleware to add version to request
   */
  middleware(): RequestHandler {
    return (req: Request, res: Response, next: NextFunction) => {
      const version = this.extractVersion(req);
      
      // Attach version to request
      (req as VersionedRequest).apiVersion = version;
      
      // Add version header to response
      res.setHeader('X-API-Version', version);
      
      logger.debug(`API Version: ${version} for ${req.method} ${req.path}`);
      
      next();
    };
  }

  /**
   * Route handler that supports multiple versions
   */
  static versionedRoute(handlers: VersionedRoute): RequestHandler {
    return (req: Request, res: Response, next: NextFunction) => {
      const version = (req as VersionedRequest).apiVersion || 'v1';
      const handler = handlers[version];

      if (!handler) {
        return res.status(400).json({
          success: false,
          message: `API version ${version} is not supported for this endpoint`,
          supportedVersions: Object.keys(handlers),
        });
      }

      return handler(req, res, next);
    };
  }

  /**
   * Deprecation warning middleware
   */
  static deprecationWarning(version: ApiVersion, deprecationDate: string, removalDate: string): RequestHandler {
    return (req: Request, res: Response, next: NextFunction) => {
      const currentVersion = (req as VersionedRequest).apiVersion;
      
      if (currentVersion === version) {
        res.setHeader('X-API-Deprecation-Warning', `This version will be removed on ${removalDate}`);
        res.setHeader('X-API-Deprecation-Date', deprecationDate);
        res.setHeader('X-API-Sunset', removalDate);
        
        logger.warn(`Deprecated API version ${version} used: ${req.method} ${req.path}`);
      }
      
      next();
    };
  }

  /**
   * Version gating - block access to specific versions
   */
  static requireVersion(...allowedVersions: ApiVersion[]): RequestHandler {
    return (req: Request, res: Response, next: NextFunction) => {
      const version = (req as VersionedRequest).apiVersion || 'v1';
      
      if (!allowedVersions.includes(version as ApiVersion)) {
        return res.status(400).json({
          success: false,
          message: `This endpoint is only available in API versions: ${allowedVersions.join(', ')}`,
          currentVersion: version,
        });
      }
      
      next();
    };
  }
}

// Create default instance
export const apiVersioning = new ApiVersioning('v1');

// Helper to get version from request in controllers
export const getApiVersion = (req: Request): ApiVersion => {
  return (req as VersionedRequest).apiVersion || 'v1';
};

// Export for use in routes
export default apiVersioning;

/**
 * Example Usage:
 * 
 * // In routes file:
 * import { apiVersioning, ApiVersioning } from '../middleware/apiVersioning';
 * 
 * // Add versioning middleware
 * router.use(apiVersioning.middleware());
 * 
 * // Versioned route handler
 * router.get('/products', ApiVersioning.versionedRoute({
 *   v1: async (req, res) => {
 *     // v1 implementation
 *     res.json({ version: 'v1', products: [] });
 *   },
 *   v2: async (req, res) => {
 *     // v2 implementation with new features
 *     res.json({ version: 'v2', products: [], metadata: {} });
 *   }
 * }));
 * 
 * // Require specific version
 * router.get('/new-feature', 
 *   ApiVersioning.requireVersion('v2'),
 *   handler
 * );
 */
