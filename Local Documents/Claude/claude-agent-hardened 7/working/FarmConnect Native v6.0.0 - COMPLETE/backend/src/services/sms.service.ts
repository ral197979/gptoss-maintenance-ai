import twilio from 'twilio';
import logger from '../utils/logger';

const TWILIO_ACCOUNT_SID = process.env.TWILIO_ACCOUNT_SID;
const TWILIO_AUTH_TOKEN = process.env.TWILIO_AUTH_TOKEN;
const TWILIO_PHONE_NUMBER = process.env.TWILIO_PHONE_NUMBER;

let twilioClient: ReturnType<typeof twilio> | null = null;

// Initialize Twilio client if credentials are available
if (TWILIO_ACCOUNT_SID && TWILIO_AUTH_TOKEN) {
  try {
    twilioClient = twilio(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN);
  } catch (error) {
    logger.error('Failed to initialize Twilio client:', error);
  }
}

export const sendSMS = async (to: string, message: string): Promise<boolean> => {
  if (!twilioClient || !TWILIO_PHONE_NUMBER) {
    logger.warn('Twilio not configured. SMS message would have been sent to:', to);
    logger.warn('Message:', message);
    return false;
  }

  try {
    const result = await twilioClient.messages.create({
      body: message,
      from: TWILIO_PHONE_NUMBER,
      to: to
    });

    logger.info('SMS sent successfully:', result.sid);
    return true;
  } catch (error) {
    logger.error('Failed to send SMS:', error);
    return false;
  }
};

export const sendBulkSMS = async (recipients: string[], message: string): Promise<{ sent: number; failed: number }> => {
  let sent = 0;
  let failed = 0;

  for (const recipient of recipients) {
    const success = await sendSMS(recipient, message);
    if (success) {
      sent++;
    } else {
      failed++;
    }

    // Add delay to avoid rate limits
    await new Promise(resolve => setTimeout(resolve, 100));
  }

  return { sent, failed };
};

export const sendVerificationCode = async (phone: string, code: string): Promise<boolean> => {
  const message = `Your FarmConnect verification code is: ${code}. Valid for 10 minutes.`;
  return sendSMS(phone, message);
};

export const sendPriceAlert = async (phone: string, cropType: string, priceChange: number): Promise<boolean> => {
  const direction = priceChange > 0 ? 'up' : 'down';
  const message = `FarmConnect Alert: ${cropType} prices are ${direction} ${Math.abs(priceChange)}%! Check the app for details.`;
  return sendSMS(phone, message);
};
