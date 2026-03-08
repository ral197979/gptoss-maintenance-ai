import prisma from '../../lib/prisma';
import axios from 'axios';
import crypto from 'crypto';
import logger from '../../utils/logger';

// Encrypt OAuth tokens before storing in database
const TOKEN_ENCRYPTION_KEY = process.env.OAUTH_ENCRYPTION_KEY || process.env.JWT_SECRET || '';
function encryptToken(plaintext: string): string {
  if (!plaintext) return plaintext;
  const key = crypto.scryptSync(TOKEN_ENCRYPTION_KEY, 'oauth-salt', 32);
  const iv = crypto.randomBytes(16);
  const cipher = crypto.createCipheriv('aes-256-gcm', key, iv);
  let encrypted = cipher.update(plaintext, 'utf8', 'hex');
  encrypted += cipher.final('hex');
  const tag = cipher.getAuthTag().toString('hex');
  return `${iv.toString('hex')}:${tag}:${encrypted}`;
}
// import { OAuth2Client } from 'google-auth-library';

export interface SocialAuthProfile {
  provider: 'GOOGLE' | 'FACEBOOK' | 'APPLE' | 'TWITTER';
  providerId: string;
  email: string;
  firstName?: string;
  lastName?: string;
  profilePicture?: string;
  accessToken: string;
  refreshToken?: string;
}

export class SocialAuthService {
  /**
   * Authenticate with Google
   */
  async authenticateWithGoogle(tokenId: string): Promise<SocialAuthProfile> {
    if (!process.env.GOOGLE_CLIENT_ID) {
      throw new Error('Google authentication not configured');
    }

    // When Google OAuth is configured, use this:
    /*
    const client = new OAuth2Client(process.env.GOOGLE_CLIENT_ID);
    
    const ticket = await client.verifyIdToken({
      idToken: tokenId,
      audience: process.env.GOOGLE_CLIENT_ID
    });
    
    const payload = ticket.getPayload();
    
    if (!payload) {
      throw new Error('Invalid Google token');
    }
    
    return {
      provider: 'GOOGLE',
      providerId: payload.sub,
      email: payload.email!,
      firstName: payload.given_name,
      lastName: payload.family_name,
      profilePicture: payload.picture,
      accessToken: tokenId
    };
    */

    // Google OAuth library is not yet configured
    throw new Error('Google OAuth verification not yet implemented. Configure google-auth-library to enable.');
  }

  /**
   * Authenticate with Facebook
   */
  async authenticateWithFacebook(accessToken: string): Promise<SocialAuthProfile> {
    if (!process.env.FACEBOOK_APP_ID) {
      throw new Error('Facebook authentication not configured');
    }

    try {
      // Verify token with Facebook
      const response = await axios.get(
        `https://graph.facebook.com/me?fields=id,email,first_name,last_name,picture&access_token=${accessToken}`
      );

      const data = response.data;

      return {
        provider: 'FACEBOOK',
        providerId: data.id,
        email: data.email,
        firstName: data.first_name,
        lastName: data.last_name,
        profilePicture: data.picture?.data?.url,
        accessToken
      };
    } catch (error) {
      logger.error('Facebook token verification failed:', error);
      throw new Error('Invalid Facebook token');
    }
  }

  /**
   * Authenticate with Apple
   */
  async authenticateWithApple(identityToken: string): Promise<SocialAuthProfile> {
    if (!process.env.APPLE_CLIENT_ID) {
      throw new Error('Apple authentication not configured');
    }

    // Apple Sign In implementation
    // This requires additional JWT verification with Apple's public keys
    
    // Apple Sign In library is not yet configured
    throw new Error('Apple Sign In verification not yet implemented. Configure apple-auth to enable.');
  }

  /**
   * Find or create user from social profile
   */
  async findOrCreateUserFromSocial(profile: SocialAuthProfile) {
    // Check if user exists with this social account
    let socialAccount = await prisma.socialAccount.findUnique({
      where: {
        provider_providerId: {
          provider: profile.provider,
          providerId: profile.providerId
        }
      },
      include: { user: true }
    });

    if (socialAccount) {
      // Update access token (encrypted at rest)
      await prisma.socialAccount.update({
        where: { id: socialAccount.id },
        data: {
          accessToken: encryptToken(profile.accessToken),
          refreshToken: profile.refreshToken ? encryptToken(profile.refreshToken) : undefined,
          lastUsed: new Date()
        }
      });

      return socialAccount.user;
    }

    // Check if user exists with this email
    let user = await prisma.user.findUnique({
      where: { email: profile.email }
    });

    if (!user) {
      // Create new user
      user = await prisma.user.create({
        data: {
          email: profile.email,
          firstName: profile.firstName || '',
          lastName: profile.lastName || '',
          profilePicture: profile.profilePicture,
          role: 'CUSTOMER',
          status: 'ACTIVE',
          emailVerified: true, // Social accounts are pre-verified
          // SECURITY: Generate a random unusable password for social accounts
          // An empty string would allow login via bcrypt.compare('', hash)
          password: require('crypto').randomBytes(32).toString('hex')
        }
      });
    }

    // Link social account
    await prisma.socialAccount.create({
      data: {
        userId: user.id,
        provider: profile.provider,
        providerId: profile.providerId,
        accessToken: encryptToken(profile.accessToken),
        refreshToken: profile.refreshToken ? encryptToken(profile.refreshToken) : undefined,
        profileData: profile as unknown as Record<string, unknown>,
        lastUsed: new Date()
      }
    });

    return user;
  }

  /**
   * Unlink social account
   */
  async unlinkSocialAccount(userId: string, provider: string) {
    // Check if user has a password (can't unlink if it's the only login method)
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { password: true }
    });

    const socialAccounts = await prisma.socialAccount.count({
      where: { userId }
    });

    if (!user?.password && socialAccounts <= 1) {
      throw new Error('Cannot unlink the only login method. Set a password first.');
    }

    await prisma.socialAccount.deleteMany({
      where: {
        userId,
        provider
      }
    });
  }

  /**
   * Get linked social accounts for user
   */
  async getLinkedAccounts(userId: string) {
    return await prisma.socialAccount.findMany({
      where: { userId },
      select: {
        provider: true,
        lastUsed: true,
        createdAt: true
      }
    });
  }

  /**
   * Link additional social account to existing user
   */
  async linkSocialAccount(userId: string, profile: SocialAuthProfile) {
    // Check if this social account is already linked to another user
    const existing = await prisma.socialAccount.findUnique({
      where: {
        provider_providerId: {
          provider: profile.provider,
          providerId: profile.providerId
        }
      }
    });

    if (existing) {
      throw new Error('This social account is already linked to another user');
    }

    // Link to current user
    await prisma.socialAccount.create({
      data: {
        userId,
        provider: profile.provider,
        providerId: profile.providerId,
        accessToken: encryptToken(profile.accessToken),
        refreshToken: profile.refreshToken ? encryptToken(profile.refreshToken) : undefined,
        profileData: profile as unknown as Record<string, unknown>,
        lastUsed: new Date()
      }
    });
  }

  /**
   * Generate OAuth URLs for frontend
   */
  getOAuthUrls() {
    const baseUrl = process.env.FRONTEND_URL || 'http://localhost:3000';
    
    return {
      google: `https://accounts.google.com/o/oauth2/v2/auth?client_id=${process.env.GOOGLE_CLIENT_ID}&redirect_uri=${baseUrl}/auth/google/callback&response_type=code&scope=email profile`,
      facebook: `https://www.facebook.com/v12.0/dialog/oauth?client_id=${process.env.FACEBOOK_APP_ID}&redirect_uri=${baseUrl}/auth/facebook/callback&scope=email`,
      apple: `https://appleid.apple.com/auth/authorize?client_id=${process.env.APPLE_CLIENT_ID}&redirect_uri=${baseUrl}/auth/apple/callback&response_type=code&scope=email name`,
    };
  }
}

export const socialAuthService = new SocialAuthService();
