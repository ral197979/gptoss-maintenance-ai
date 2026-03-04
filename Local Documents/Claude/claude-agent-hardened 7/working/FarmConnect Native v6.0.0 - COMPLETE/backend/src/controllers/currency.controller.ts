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
  } catch (error) {
    logger.error('Get exchange rates error:', error);
    res.status(500).json({
      success: false,
      message: 'Failed to fetch exchange rates',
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

    const parsedAmount = Number(amount);
    if (!amount || isNaN(parsedAmount) || parsedAmount <= 0) {
      return res.status(400).json({
        success: false,
        message: 'Invalid amount',
      });
    }

    const result = await currencyService.convert(
      parsedAmount,
      from as string,
      to as string
    );

    res.json({
      success: true,
      data: result,
    });
  } catch (error) {
    logger.error('Currency conversion error:', error);
    res.status(500).json({
      success: false,
      message: 'Failed to convert currency',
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

    const parsedAmount = Number(amount);
    if (!amount || isNaN(parsedAmount) || parsedAmount <= 0) {
      return res.status(400).json({
        success: false,
        message: 'Invalid amount',
      });
    }

    const results = await currencyService.convertToMultiple(
      parsedAmount,
      from as string,
      targetCurrencies
    );

    res.json({
      success: true,
      data: results,
    });
  } catch (error) {
    logger.error('Multiple currency conversion error:', error);
    res.status(500).json({
      success: false,
      message: 'Failed to convert currencies',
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
  } catch (error) {
    logger.error('Get supported currencies error:', error);
    res.status(500).json({
      success: false,
      message: 'Failed to fetch supported currencies',
    });
  }
};
