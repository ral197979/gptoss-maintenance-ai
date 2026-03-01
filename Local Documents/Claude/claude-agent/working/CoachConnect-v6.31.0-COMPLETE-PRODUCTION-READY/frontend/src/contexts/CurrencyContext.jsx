import React, { createContext, useContext, useState, useEffect } from 'react';
import api from '../services/api';

const CurrencyContext = createContext();

export const useCurrency = () => {
  const context = useContext(CurrencyContext);
  if (!context) {
    throw new Error('useCurrency must be used within CurrencyProvider');
  }
  return context;
};

export const CurrencyProvider = ({ children }) => {
  const [currentCurrency, setCurrentCurrency] = useState('USD');
  const [currencies, setCurrencies] = useState([]);
  const [exchangeRates, setExchangeRates] = useState({});
  const [loading, setLoading] = useState(true);

  // Load available currencies
  useEffect(() => {
    const fetchCurrencies = async () => {
      try {
        const response = await api.get('/currency/currencies');
        if (response.data.success) {
          setCurrencies(response.data.currencies);
        }
      } catch (error) {
        console.error('Error fetching currencies:', error);
      }
    };

    fetchCurrencies();
  }, []);

  // Load user's currency preference on mount
  useEffect(() => {
    const loadUserPreference = async () => {
      setLoading(true);
      try {
        const token = localStorage.getItem('token');
        if (token) {
          const response = await api.get('/currency/user-preference');
          if (response.data.success) {
            setCurrentCurrency(response.data.currency_code);
          }
        } else {
          // Try to detect from browser locale or use default
          const storedCurrency = localStorage.getItem('preferredCurrency');
          if (storedCurrency) {
            setCurrentCurrency(storedCurrency);
          }
        }
      } catch (error) {
        console.error('Error loading currency preference:', error);
      } finally {
        setLoading(false);
      }
    };

    loadUserPreference();
  }, []);

  const getExchangeRate = async (fromCurrency, toCurrency) => {
    if (fromCurrency === toCurrency) return 1;

    const cacheKey = `${fromCurrency}-${toCurrency}`;
    
    // Check cache
    if (exchangeRates[cacheKey]) {
      return exchangeRates[cacheKey];
    }

    try {
      const response = await api.get('/currency/exchange-rate', {
        params: { from: fromCurrency, to: toCurrency }
      });
      
      if (response.data.success) {
        const rate = response.data.rate;
        
        // Cache the rate
        setExchangeRates(prev => ({
          ...prev,
          [cacheKey]: rate
        }));
        
        return rate;
      }
    } catch (error) {
      console.error('Error fetching exchange rate:', error);
      return 1; // Fallback to 1:1 ratio
    }
  };

  const convert = async (amount, fromCurrency, toCurrency = currentCurrency) => {
    if (fromCurrency === toCurrency) return amount;

    try {
      const response = await api.post('/currency/convert', {
        amount,
        from_currency: fromCurrency,
        to_currency: toCurrency
      });
      
      if (response.data.success) {
        return response.data.converted_amount;
      }
    } catch (error) {
      console.error('Error converting currency:', error);
      // Fallback to exchange rate method
      const rate = await getExchangeRate(fromCurrency, toCurrency);
      return amount * rate;
    }
  };

  const formatAmount = async (amount, currencyCode = currentCurrency) => {
    try {
      const response = await api.post('/currency/format', {
        amount,
        currency_code: currencyCode
      });
      
      if (response.data.success) {
        return response.data.formatted;
      }
    } catch (error) {
      console.error('Error formatting amount:', error);
    }

    // Fallback formatting
    const currency = currencies.find(c => c.code === currencyCode) || {
      symbol: '$',
      decimal_places: 2
    };

    const formatted = Number(amount).toFixed(currency.decimal_places);
    return `${currency.symbol}${formatted}`;
  };

  const convertAndFormat = async (amount, fromCurrency, toCurrency = currentCurrency) => {
    const converted = await convert(amount, fromCurrency, toCurrency);
    return await formatAmount(converted, toCurrency);
  };

  const changeCurrency = async (currencyCode) => {
    setCurrentCurrency(currencyCode);
    
    // Save preference
    try {
      const token = localStorage.getItem('token');
      if (token) {
        await api.post('/currency/user-preference', {
          currency_code: currencyCode
        });
      } else {
        // Store in localStorage for non-authenticated users
        localStorage.setItem('preferredCurrency', currencyCode);
      }
    } catch (error) {
      console.error('Error saving currency preference:', error);
    }
  };

  const getCurrentCurrencyInfo = () => {
    return currencies.find(c => c.code === currentCurrency) || {
      code: 'USD',
      name: 'US Dollar',
      symbol: '$',
      decimal_places: 2
    };
  };

  // Price component that auto-converts
  const Price = ({ amount, currency, className = '' }) => {
    const [displayPrice, setDisplayPrice] = useState('...');

    useEffect(() => {
      const updatePrice = async () => {
        if (amount && currency) {
          const formatted = await convertAndFormat(amount, currency, currentCurrency);
          setDisplayPrice(formatted);
        }
      };

      updatePrice();
    }, [amount, currency, currentCurrency]);

    return <span className={className}>{displayPrice}</span>;
  };

  const value = {
    currentCurrency,
    currencies,
    exchangeRates,
    loading,
    getExchangeRate,
    convert,
    formatAmount,
    convertAndFormat,
    changeCurrency,
    getCurrentCurrencyInfo,
    Price
  };

  return (
    <CurrencyContext.Provider value={value}>
      {children}
    </CurrencyContext.Provider>
  );
};
