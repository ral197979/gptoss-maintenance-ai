import { Request, Response } from 'express';
import currencyService from '../services/currency/exchange-rate.service';
import logger from '../utils/logger';

// @desc    Get exchange rates for a base currency
export const getExchangeRates = async (req: Request, res: Response) => {
  try {
    const { base = 'USD' } = req.query;

    if (!currencyService.isValidCurrency(base as string)) {
      return res.status(400).json({
        success: false,
        message: 'Invalid base currency',
      });
    }

    const rates = await currencyService.getExchangeRates(base as string);

    res.json({
      success: true,
      data: rates,
    });
  } catch (error: any) {
    logger.error('Get exchange rates error');
    res.status(500).json({
      success: false,
      message: 'Failed to fetch exchange rates',
      error: error.message,
    });
  }
};

// @desc    Convert currency
export const convertCurrency = async (req: Request, res: Response) => {
  try {
    const { amount, from, to } = req.query;

    if (!currencyService.isValidCurrency(from as string)) {
      return res.status(400).json({
        success: false,
        message: 'Invalid source currency',
      });
    }

    if (!currencyService.isValidCurrency(to as string)) {
      return res.status(400).json({
        success: false,
        message: 'Invalid target currency',
      });
    }

    const result = await currencyService.convert(
      Number(amount),
      from as string,
      to as string
    );

    res.json({
      success: true,
      data: result,
    });
  } catch (error: any) {
    logger.error('Currency conversion error');
    res.status(500).json({
      success: false,
      message: 'Failed to convert currency',
      error: error.message,
    });
  }
};

// @desc    Convert to multiple currencies
export const getMultipleConversions = async (req: Request, res: Response) => {
  try {
    const { amount, from, to } = req.query;

    if (!currencyService.isValidCurrency(from as string)) {
      return res.status(400).json({
        success: false,
        message: 'Invalid source currency',
      });
    }

    // Parse target currencies (comma-separated)
    const targetCurrencies = (to as string).split(',').map(c => c.trim());

    // Validate all target currencies
    for (const currency of targetCurrencies) {
      if (!currencyService.isValidCurrency(currency)) {
        return res.status(400).json({
          success: false,
          message: `Invalid target currency: ${currency}`,
        });
      }
    }

    const results = await currencyService.convertToMultiple(
      Number(amount),
      from as string,
      targetCurrencies
    );

    res.json({
      success: true,
      data: results,
    });
  } catch (error: any) {
    logger.error('Multiple currency conversion error');
    res.status(500).json({
      success: false,
      message: 'Failed to convert currencies',
      error: error.message,
    });
  }
};

// @desc    Get supported currencies
export const getSupportedCurrencies = async (req: Request, res: Response) => {
  try {
    const currencies = currencyService.getSupportedCurrencies();

    res.json({
      success: true,
      data: currencies,
    });
  } catch (error: any) {
    logger.error('Get supported currencies error');
    res.status(500).json({
      success: false,
      message: 'Failed to fetch supported currencies',
      error: error.message,
    });
  }
};
