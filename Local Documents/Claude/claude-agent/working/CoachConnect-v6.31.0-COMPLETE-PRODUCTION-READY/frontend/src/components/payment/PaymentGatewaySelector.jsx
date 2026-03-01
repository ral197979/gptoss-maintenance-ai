import React, { useState, useEffect, useMemo } from 'react';
import { 
  CreditCard, 
  Globe, 
  Shield, 
  Clock, 
  DollarSign,
  Check,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Star,
  Zap
} from 'lucide-react';

/**
 * PaymentGatewaySelector Component
 * CoachConnect v4.4.0
 * 
 * Intelligent payment gateway selection with fee comparison
 * Supports 34 payment gateways across 6 global regions
 */

const PaymentGatewaySelector = ({ 
  amount, 
  currency = 'USD', 
  country = 'US',
  onSelect,
  onError,
  showComparison = true,
  autoSelect = true
}) => {
  const [gateways, setGateways] = useState([]);
  const [selectedGateway, setSelectedGateway] = useState(null);
  const [recommendation, setRecommendation] = useState(null);
  const [loading, setLoading] = useState(true);
  const [showDetails, setShowDetails] = useState(false);
  const [feeComparison, setFeeComparison] = useState([]);

  // Fetch available gateways
  useEffect(() => {
    fetchGateways();
  }, [currency, country]);

  // Get gateway recommendation
  useEffect(() => {
    if (amount > 0) {
      fetchRecommendation();
    }
  }, [amount, currency, country]);

  const fetchGateways = async () => {
    try {
      setLoading(true);
      const response = await fetch(
        `/api/v1/gateways?currency=${currency}&country=${country}`,
        {
          headers: {
            'Authorization': `Bearer ${localStorage.getItem('token')}`
          }
        }
      );

      if (!response.ok) throw new Error('Failed to fetch gateways');

      const data = await response.json();
      setGateways(data.gateways || []);
      
      // Auto-select first gateway if enabled
      if (autoSelect && data.gateways?.length > 0) {
        handleGatewaySelect(data.gateways[0]);
      }
    } catch (error) {
      console.error('Error fetching gateways:', error);
      onError?.(error.message);
    } finally {
      setLoading(false);
    }
  };

  const fetchRecommendation = async () => {
    try {
      const response = await fetch('/api/v1/gateways/recommend', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('token')}`
        },
        body: JSON.stringify({
          amount,
          currency,
          country,
          payment_method_type: 'card'
        })
      });

      if (!response.ok) throw new Error('Failed to get recommendation');

      const data = await response.json();
      setRecommendation(data.recommended);
      setFeeComparison(data.alternatives || []);
      
      // Auto-select recommended gateway
      if (autoSelect && data.recommended) {
        const gateway = gateways.find(g => g.gateway_id === data.recommended.gateway_id);
        if (gateway) {
          handleGatewaySelect(gateway);
        }
      }
    } catch (error) {
      console.error('Error fetching recommendation:', error);
    }
  };

  const handleGatewaySelect = (gateway) => {
    setSelectedGateway(gateway);
    onSelect?.(gateway);
  };

  const calculateFee = (gateway) => {
    if (!amount) return 0;
    const transactionFee = (amount * gateway.fees.transaction_percent / 100);
    const fixedFee = gateway.fees.fixed_cents / 100;
    return (transactionFee + fixedFee).toFixed(2);
  };

  const getNetAmount = (gateway) => {
    if (!amount) return amount;
    const fee = calculateFee(gateway);
    return (amount - fee).toFixed(2);
  };

  const formatCurrency = (value) => {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: currency
    }).format(value);
  };

  const getRegionName = (region) => {
    const regionNames = {
      north_america: 'North America',
      europe: 'Europe',
      asia_pacific: 'Asia Pacific',
      middle_east_africa: 'Middle East & Africa',
      latin_america: 'Latin America',
      south_asia: 'South Asia'
    };
    return regionNames[region] || region;
  };

  const getGatewayLogo = (gatewayId) => {
    // Map of gateway IDs to logo components/images
    const logos = {
      stripe_us: '💳',
      stripe_eu: '💳',
      stripe_apac: '💳',
      paypal_us: '🅿️',
      square_us: '⬛',
      razorpay_in: '🇮🇳',
      mercadopago: '🇧🇷',
      alipay_cn: '🇨🇳',
      wechat_pay: '💬',
      paystack_ng: '🇳🇬',
      // Add more logos as needed
    };
    return logos[gatewayId] || '💰';
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center p-8">
        <div className="animate-spin rounded-full h-8 w-8 border-t-2 border-b-2 border-blue-500"></div>
        <span className="ml-3 text-gray-600">Loading payment gateways...</span>
      </div>
    );
  }

  if (gateways.length === 0) {
    return (
      <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4">
        <div className="flex items-start">
          <AlertCircle className="h-5 w-5 text-yellow-600 mt-0.5" />
          <div className="ml-3">
            <h3 className="text-sm font-medium text-yellow-800">
              No payment gateways available
            </h3>
            <p className="mt-1 text-sm text-yellow-700">
              No payment gateways are available for {currency} in {country}.
              Please contact support for assistance.
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Recommendation Banner */}
      {recommendation && (
        <div className="bg-gradient-to-r from-green-50 to-blue-50 border border-green-200 rounded-lg p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center">
              <Star className="h-5 w-5 text-yellow-500 fill-current" />
              <span className="ml-2 text-sm font-semibold text-gray-800">
                Recommended Gateway
              </span>
            </div>
            <div className="flex items-center space-x-4">
              <div className="text-right">
                <p className="text-lg font-bold text-gray-900">
                  {recommendation.name}
                </p>
                <p className="text-xs text-gray-600">
                  Lowest fees • {recommendation.settlement_days} day settlement
                </p>
              </div>
              <button
                onClick={() => {
                  const gateway = gateways.find(g => g.gateway_id === recommendation.gateway_id);
                  if (gateway) handleGatewaySelect(gateway);
                }}
                className="px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 transition-colors"
              >
                Select
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Gateway Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {gateways.map((gateway) => {
          const isSelected = selectedGateway?.gateway_id === gateway.gateway_id;
          const isRecommended = recommendation?.gateway_id === gateway.gateway_id;
          const fee = calculateFee(gateway);
          const netAmount = getNetAmount(gateway);

          return (
            <div
              key={gateway.gateway_id}
              className={`
                relative border rounded-lg p-4 cursor-pointer transition-all
                ${isSelected 
                  ? 'border-blue-500 bg-blue-50 shadow-lg' 
                  : 'border-gray-200 hover:border-gray-300 hover:shadow-md'
                }
              `}
              onClick={() => handleGatewaySelect(gateway)}
            >
              {/* Recommended Badge */}
              {isRecommended && (
                <div className="absolute -top-2 -right-2 bg-yellow-500 text-white text-xs px-2 py-1 rounded-full flex items-center">
                  <Zap className="h-3 w-3 mr-1" />
                  Best
                </div>
              )}

              {/* Selected Indicator */}
              {isSelected && (
                <div className="absolute top-4 right-4">
                  <div className="bg-blue-500 rounded-full p-1">
                    <Check className="h-4 w-4 text-white" />
                  </div>
                </div>
              )}

              {/* Gateway Info */}
              <div className="flex items-start space-x-3">
                <div className="text-2xl">{getGatewayLogo(gateway.gateway_id)}</div>
                <div className="flex-1">
                  <h3 className="font-semibold text-gray-900">{gateway.name}</h3>
                  <p className="text-xs text-gray-500">{getRegionName(gateway.region)}</p>
                </div>
              </div>

              {/* Fee Information */}
              {amount > 0 && (
                <div className="mt-3 pt-3 border-t border-gray-100">
                  <div className="flex justify-between text-sm">
                    <span className="text-gray-600">Transaction Fee:</span>
                    <span className="font-medium text-gray-900">{formatCurrency(fee)}</span>
                  </div>
                  <div className="flex justify-between text-sm mt-1">
                    <span className="text-gray-600">You Receive:</span>
                    <span className="font-bold text-green-600">{formatCurrency(netAmount)}</span>
                  </div>
                </div>
              )}

              {/* Features */}
              <div className="mt-3 flex flex-wrap gap-2">
                {gateway.features.recurring && (
                  <span className="inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-purple-100 text-purple-800">
                    Recurring
                  </span>
                )}
                {gateway.features['3ds'] && (
                  <span className="inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-green-100 text-green-800">
                    <Shield className="h-3 w-3 mr-1" />
                    3DS
                  </span>
                )}
                {gateway.features.instant_payouts && (
                  <span className="inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-blue-100 text-blue-800">
                    <Zap className="h-3 w-3 mr-1" />
                    Instant
                  </span>
                )}
              </div>

              {/* Settlement Time */}
              <div className="mt-2 flex items-center text-xs text-gray-500">
                <Clock className="h-3 w-3 mr-1" />
                {gateway.settlement.days} day{gateway.settlement.days !== 1 ? 's' : ''} settlement
              </div>
            </div>
          );
        })}
      </div>

      {/* Fee Comparison Table */}
      {showComparison && feeComparison.length > 0 && amount > 0 && (
        <div className="mt-6">
          <button
            onClick={() => setShowDetails(!showDetails)}
            className="flex items-center justify-between w-full p-4 bg-gray-50 rounded-t-lg hover:bg-gray-100 transition-colors"
          >
            <div className="flex items-center">
              <DollarSign className="h-5 w-5 text-gray-600 mr-2" />
              <span className="font-medium text-gray-900">Fee Comparison</span>
              <span className="ml-2 text-sm text-gray-500">
                ({feeComparison.length + 1} gateways)
              </span>
            </div>
            {showDetails ? (
              <ChevronUp className="h-5 w-5 text-gray-600" />
            ) : (
              <ChevronDown className="h-5 w-5 text-gray-600" />
            )}
          </button>

          {showDetails && (
            <div className="bg-white border border-t-0 border-gray-200 rounded-b-lg overflow-hidden">
              <table className="min-w-full divide-y divide-gray-200">
                <thead className="bg-gray-50">
                  <tr>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Gateway
                    </th>
                    <th className="px-4 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Fee
                    </th>
                    <th className="px-4 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Net Amount
                    </th>
                    <th className="px-4 py-3 text-center text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Settlement
                    </th>
                  </tr>
                </thead>
                <tbody className="bg-white divide-y divide-gray-200">
                  {/* Add recommended gateway first if exists */}
                  {recommendation && (
                    <tr className="bg-green-50">
                      <td className="px-4 py-3 whitespace-nowrap">
                        <div className="flex items-center">
                          <Star className="h-4 w-4 text-yellow-500 fill-current mr-2" />
                          <span className="text-sm font-medium text-gray-900">
                            {recommendation.name}
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-right text-sm text-gray-900">
                        {formatCurrency(recommendation.fees.transaction_fee / 100)}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-right text-sm font-semibold text-green-600">
                        {formatCurrency(recommendation.fees.net_amount / 100)}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-center text-sm text-gray-500">
                        {recommendation.settlement_days} day{recommendation.settlement_days !== 1 ? 's' : ''}
                      </td>
                    </tr>
                  )}
                  
                  {/* Add alternatives */}
                  {feeComparison.map((gateway, index) => (
                    <tr key={index} className="hover:bg-gray-50">
                      <td className="px-4 py-3 whitespace-nowrap text-sm text-gray-900">
                        {gateway.name}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-right text-sm text-gray-900">
                        {formatCurrency(gateway.fees.transaction_fee / 100)}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-right text-sm text-gray-900">
                        {formatCurrency(gateway.fees.net_amount / 100)}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-center text-sm text-gray-500">
                        {gateway.settlement_days} day{gateway.settlement_days !== 1 ? 's' : ''}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Selected Gateway Summary */}
      {selectedGateway && amount > 0 && (
        <div className="mt-6 bg-blue-50 border border-blue-200 rounded-lg p-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-medium text-blue-900">
                Payment Summary
              </h3>
              <p className="mt-1 text-sm text-blue-700">
                Processing with {selectedGateway.name}
              </p>
            </div>
            <div className="text-right">
              <p className="text-xs text-blue-600">Transaction Amount</p>
              <p className="text-lg font-bold text-blue-900">{formatCurrency(amount)}</p>
              <p className="text-xs text-blue-600 mt-1">Processing Fee</p>
              <p className="text-sm font-medium text-blue-800">
                -{formatCurrency(calculateFee(selectedGateway))}
              </p>
              <div className="pt-2 mt-2 border-t border-blue-200">
                <p className="text-xs text-blue-600">You Receive</p>
                <p className="text-lg font-bold text-green-600">
                  {formatCurrency(getNetAmount(selectedGateway))}
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Security Badge */}
      <div className="flex items-center justify-center pt-4">
        <Shield className="h-4 w-4 text-gray-400 mr-2" />
        <span className="text-xs text-gray-500">
          All payments are secure and encrypted with PCI DSS compliance
        </span>
      </div>
    </div>
  );
};

export default PaymentGatewaySelector;