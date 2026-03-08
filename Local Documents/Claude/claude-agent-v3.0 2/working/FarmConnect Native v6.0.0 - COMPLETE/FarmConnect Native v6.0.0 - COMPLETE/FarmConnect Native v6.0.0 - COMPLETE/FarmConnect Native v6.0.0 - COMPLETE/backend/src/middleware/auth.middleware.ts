import { Request, Response, NextFunction } from 'express';
import jwt from 'jsonwebtoken';
import prisma from '../lib/prisma';
import logger from '../utils/logger';

export interface AuthRequest extends Request {
  user?: {
    userId: string;
    email: string;
    role: string;
  };
}

export const authenticate = async (
  req: AuthRequest,
  res: Response,
  next: NextFunction
) => {
  // SECURITY: Read token from httpOnly cookie (preferred) or Authorization header (backward compat)
  const token = req.cookies?.accessToken
    || (req.headers.authorization?.startsWith('Bearer ') ? req.headers.authorization.substring(7) : null);

  if (!token) {
    return res.status(401).json({
      success: false,
      message: 'No token provided. Authorization denied.',
    });
  }

  try {
    // SECURITY: Specify algorithm to prevent algorithm confusion attacks
    const decoded = jwt.verify(token, process.env.JWT_SECRET!, { algorithms: ['HS256'] }) as {
      userId: string;
      email: string;
      role: string;
    };

    // Verify user still exists and is active in DB (prevents deactivated users from accessing)
    const dbUser = await prisma.user.findUnique({
      where: { id: decoded.userId },
      select: { id: true, role: true, isActive: true },
    });

    if (!dbUser || !dbUser.isActive) {
      return res.status(401).json({
        success: false,
        message: 'Account is deactivated or does not exist.',
      });
    }

    // Use DB role (not JWT claim) to reflect real-time role changes
    req.user = { userId: decoded.userId, email: decoded.email, role: dbUser.role };
    next();
  } catch (error) {
    logger.warn('JWT verification failed:', error);
    return res.status(401).json({
      success: false,
      message: 'Invalid or expired token. Authorization denied.',
    });
  }
};

// Role-based authorization middleware
export const authorize = (...roles: string[]) => {
  return (req: AuthRequest, res: Response, next: NextFunction) => {
    if (!req.user) {
      return res.status(401).json({
        success: false,
        message: 'Authentication required',
      });
    }

    if (!roles.includes(req.user.role)) {
      return res.status(403).json({
        success: false,
        message: 'Insufficient permissions to access this resource',
      });
    }

    next();
  };
};
