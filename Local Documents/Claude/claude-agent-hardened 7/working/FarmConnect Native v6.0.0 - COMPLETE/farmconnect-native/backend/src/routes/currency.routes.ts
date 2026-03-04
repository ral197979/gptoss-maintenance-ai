import { Router } from 'express';
import { query } from 'express-validator';
import { validate } from '../middleware/validate.middleware';
import {
  getExchangeRates,
  convertCurrency,
  getSupportedCurrencies,
  getMultipleConversions,
} from '../controllers/currency.controller';

const router = Router();

// Validation rules
const convertValidation = [
  query('amount').isFloat({ min: 0 }).withMessage('Amount must be a positive number'),
  query('from').isString().isLength({ min: 3, max: 3 }).withMessage('Invalid from currency'),
  query('to').isString().isLength({ min: 3, max: 3 }).withMessage('Invalid to currency'),
];

const ratesValidation = [
  query('base').optional().isString().isLength({ min: 3, max: 3 }).withMessage('Invalid base currency'),
];

const multipleConversionValidation = [
  query('amount').isFloat({ min: 0 }).withMessage('Amount must be a positive number'),
  query('from').isString().isLength({ min: 3, max: 3 }).withMessage('Invalid from currency'),
  query('to').isString().notEmpty().withMessage('Target currencies required'),
];

// @route   GET /api/currency/rates
// @desc    Get exchange rates for a base currency
// @access  Public
router.get('/rates', ratesValidation, validate, getExchangeRates);

// @route   GET /api/currency/convert
// @desc    Convert amount from one currency to another
// @access  Public
router.get('/convert', convertValidation, validate, convertCurrency);

// @route   GET /api/currency/convert-multiple
// @desc    Convert amount to multiple currencies
// @access  Public
router.get('/convert-multiple', multipleConversionValidation, validate, getMultipleConversions);

// @route   GET /api/currency/supported
// @desc    Get list of supported currencies
// @access  Public
router.get('/supported', getSupportedCurrencies);

export default router;
