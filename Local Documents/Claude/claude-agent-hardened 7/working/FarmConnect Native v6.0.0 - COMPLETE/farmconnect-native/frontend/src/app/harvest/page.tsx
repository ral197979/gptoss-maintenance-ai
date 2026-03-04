'use client'

import { useState } from 'react'
import { Calendar, TrendingUp, Users, DollarSign, AlertCircle, CheckCircle, Clock } from 'lucide-react'

export default function HarvestForecastPage() {
  const [showForm, setShowForm] = useState(false)
  const [formData, setFormData] = useState({
    cropType: '',
    cropVariety: '',
    quantity: '',
    unit: 'kg',
    expectedDate: '',
    farmLocation: '',
    quality: 'Grade B',
    certifications: []
  })
  const [forecast, setForecast] = useState<any>(null)
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)

    try {
      const response = await fetch('/api/harvests', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData)
      })

      const data = await response.json()
      setForecast(data.forecast)
      setShowForm(false)
    } catch (error) {
      console.error('Error:', error)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 pb-20">
      {/* Header */}
      <div className="gradient-hero text-white py-8 px-6">
        <h1 className="text-3xl font-bold mb-2">AI Harvest Forecasting</h1>
        <p className="text-white/90">Maximize profits with data-driven selling decisions</p>
      </div>

      <div className="max-w-7xl mx-auto px-6 py-8">
        {/* Quick Stats */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-12 h-12 bg-green-100 rounded-xl flex items-center justify-center">
                <TrendingUp className="w-6 h-6 text-green-600" />
              </div>
              <div>
                <div className="text-2xl font-bold text-gray-900">94%</div>
                <div className="text-sm text-gray-600">Forecast Accuracy</div>
              </div>
            </div>
          </div>

          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-12 h-12 bg-blue-100 rounded-xl flex items-center justify-center">
                <DollarSign className="w-6 h-6 text-blue-600" />
              </div>
              <div>
                <div className="text-2xl font-bold text-gray-900">+23%</div>
                <div className="text-sm text-gray-600">Avg Price Increase</div>
              </div>
            </div>
          </div>

          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-12 h-12 bg-purple-100 rounded-xl flex items-center justify-center">
                <Users className="w-6 h-6 text-purple-600" />
              </div>
              <div>
                <div className="text-2xl font-bold text-gray-900">1,247</div>
                <div className="text-sm text-gray-600">Active Farmers</div>
              </div>
            </div>
          </div>

          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-12 h-12 bg-orange-100 rounded-xl flex items-center justify-center">
                <Clock className="w-6 h-6 text-orange-600" />
              </div>
              <div>
                <div className="text-2xl font-bold text-gray-900">345</div>
                <div className="text-sm text-gray-600">Active Groups</div>
              </div>
            </div>
          </div>
        </div>

        {/* Add New Harvest Button */}
        {!showForm && !forecast && (
          <button
            onClick={() => setShowForm(true)}
            className="w-full md:w-auto btn-primary mb-8"
          >
            + Add New Harvest
          </button>
        )}

        {/* Input Form */}
        {showForm && (
          <div className="bg-white rounded-3xl p-6 md:p-8 shadow-lg mb-8">
            <h2 className="text-2xl font-bold text-gray-900 mb-6">Enter Harvest Details</h2>
            
            <form onSubmit={handleSubmit} className="space-y-6">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* Crop Type */}
                <div>
                  <label className="block text-sm font-semibold text-gray-700 mb-2">
                    Crop Type *
                  </label>
                  <select
                    required
                    value={formData.cropType}
                    onChange={(e) => setFormData({...formData, cropType: e.target.value})}
                    className="input-field"
                  >
                    <option value="">Select crop</option>
                    <option value="Tomatoes">Tomatoes</option>
                    <option value="Lettuce">Lettuce</option>
                    <option value="Corn">Corn</option>
                    <option value="Wheat">Wheat</option>
                    <option value="Soybeans">Soybeans</option>
                    <option value="Rice">Rice</option>
                    <option value="Potatoes">Potatoes</option>
                    <option value="Onions">Onions</option>
                    <option value="Carrots">Carrots</option>
                    <option value="Cabbage">Cabbage</option>
                  </select>
                </div>

                {/* Variety */}
                <div>
                  <label className="block text-sm font-semibold text-gray-700 mb-2">
                    Variety (Optional)
                  </label>
                  <input
                    type="text"
                    value={formData.cropVariety}
                    onChange={(e) => setFormData({...formData, cropVariety: e.target.value})}
                    placeholder="e.g., Cherry, Roma"
                    className="input-field"
                  />
                </div>

                {/* Quantity */}
                <div>
                  <label className="block text-sm font-semibold text-gray-700 mb-2">
                    Expected Quantity *
                  </label>
                  <div className="flex gap-2">
                    <input
                      type="number"
                      required
                      min="1"
                      value={formData.quantity}
                      onChange={(e) => setFormData({...formData, quantity: e.target.value})}
                      placeholder="1000"
                      className="input-field flex-1"
                    />
                    <select
                      value={formData.unit}
                      onChange={(e) => setFormData({...formData, unit: e.target.value})}
                      className="input-field w-28"
                    >
                      <option value="kg">kg</option>
                      <option value="tons">tons</option>
                      <option value="lbs">lbs</option>
                      <option value="bushels">bushels</option>
                    </select>
                  </div>
                </div>

                {/* Expected Date */}
                <div>
                  <label className="block text-sm font-semibold text-gray-700 mb-2">
                    Expected Harvest Date *
                  </label>
                  <input
                    type="date"
                    required
                    value={formData.expectedDate}
                    onChange={(e) => setFormData({...formData, expectedDate: e.target.value})}
                    className="input-field"
                    min={new Date().toISOString().split('T')[0]}
                  />
                </div>

                {/* Location */}
                <div>
                  <label className="block text-sm font-semibold text-gray-700 mb-2">
                    Farm Location *
                  </label>
                  <input
                    type="text"
                    required
                    value={formData.farmLocation}
                    onChange={(e) => setFormData({...formData, farmLocation: e.target.value})}
                    placeholder="City, State"
                    className="input-field"
                  />
                </div>

                {/* Quality */}
                <div>
                  <label className="block text-sm font-semibold text-gray-700 mb-2">
                    Quality Grade
                  </label>
                  <select
                    value={formData.quality}
                    onChange={(e) => setFormData({...formData, quality: e.target.value})}
                    className="input-field"
                  >
                    <option value="Grade A">Grade A (Premium)</option>
                    <option value="Grade B">Grade B (Standard)</option>
                    <option value="Grade C">Grade C (Processing)</option>
                    <option value="Organic">Organic Certified</option>
                  </select>
                </div>
              </div>

              {/* Certifications */}
              <div>
                <label className="block text-sm font-semibold text-gray-700 mb-2">
                  Certifications
                </label>
                <div className="flex flex-wrap gap-3">
                  {['Organic', 'Fair Trade', 'Non-GMO', 'Rainforest Alliance'].map((cert) => (
                    <label key={cert} className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={formData.certifications.includes(cert)}
                        onChange={(e) => {
                          if (e.target.checked) {
                            setFormData({...formData, certifications: [...formData.certifications, cert]})
                          } else {
                            setFormData({...formData, certifications: formData.certifications.filter(c => c !== cert)})
                          }
                        }}
                        className="w-4 h-4 text-green-600 rounded"
                      />
                      <span className="text-sm text-gray-700">{cert}</span>
                    </label>
                  ))}
                </div>
              </div>

              {/* Buttons */}
              <div className="flex gap-4">
                <button
                  type="submit"
                  disabled={loading}
                  className="btn-primary flex-1 md:flex-none"
                >
                  {loading ? 'Generating Forecast...' : 'Generate AI Forecast'}
                </button>
                <button
                  type="button"
                  onClick={() => setShowForm(false)}
                  className="btn-secondary"
                >
                  Cancel
                </button>
              </div>
            </form>
          </div>
        )}

        {/* Forecast Results */}
        {forecast && (
          <div className="space-y-6">
            {/* Price Prediction Card */}
            <div className="bg-gradient-to-br from-green-500 to-emerald-600 rounded-3xl p-8 text-white">
              <h2 className="text-2xl font-bold mb-4">AI Price Forecast</h2>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div>
                  <div className="text-sm text-white/80 mb-1">Predicted Price</div>
                  <div className="text-4xl font-bold">${forecast.predictedPrice}</div>
                  <div className="text-sm text-white/80 mt-1">per unit</div>
                </div>
                <div>
                  <div className="text-sm text-white/80 mb-1">Price Range</div>
                  <div className="text-2xl font-bold">${forecast.minPrice} - ${forecast.maxPrice}</div>
                  <div className="text-sm text-white/80 mt-1">min-max estimate</div>
                </div>
                <div>
                  <div className="text-sm text-white/80 mb-1">Confidence</div>
                  <div className="text-4xl font-bold">{forecast.confidence}%</div>
                  <div className="text-sm text-white/80 mt-1">forecast accuracy</div>
                </div>
              </div>
              <div className="mt-6 pt-6 border-t border-white/20">
                <div className="text-sm text-white/90">Best Sell Date</div>
                <div className="text-xl font-bold">{new Date(forecast.bestSellDate).toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' })}</div>
              </div>
            </div>

            {/* Recommendations */}
            <div className="bg-white rounded-3xl p-6 md:p-8 shadow-lg">
              <h3 className="text-xl font-bold text-gray-900 mb-4">AI Recommendations</h3>
              <div className="space-y-3">
                {forecast.recommendations?.map((rec: string, index: number) => (
                  <div key={index} className="flex gap-3 p-4 bg-blue-50 rounded-xl">
                    <CheckCircle className="w-5 h-5 text-blue-600 flex-shrink-0 mt-0.5" />
                    <p className="text-gray-700">{rec}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Target Markets */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div className="bg-white rounded-3xl p-6 shadow-lg">
                <h3 className="text-lg font-bold text-gray-900 mb-4">Target Markets</h3>
                <div className="space-y-2">
                  {forecast.bestMarkets?.map((market: string, index: number) => (
                    <div key={index} className="flex items-center gap-3 p-3 bg-gray-50 rounded-xl">
                      <div className="w-8 h-8 bg-green-100 rounded-lg flex items-center justify-center text-green-600 font-bold">
                        {index + 1}
                      </div>
                      <span className="text-gray-700 font-medium">{market}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="bg-white rounded-3xl p-6 shadow-lg">
                <h3 className="text-lg font-bold text-gray-900 mb-4">Target Buyers</h3>
                <div className="space-y-2">
                  {forecast.targetBuyers?.map((buyer: string, index: number) => (
                    <div key={index} className="flex items-center gap-3 p-3 bg-gray-50 rounded-xl">
                      <Users className="w-5 h-5 text-purple-600" />
                      <span className="text-gray-700 font-medium">{buyer}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Market Trend */}
            <div className="bg-white rounded-3xl p-6 shadow-lg">
              <h3 className="text-lg font-bold text-gray-900 mb-4">Market Trend Analysis</h3>
              <div className="flex items-center gap-4 p-4 bg-gray-50 rounded-xl">
                <TrendingUp className={`w-8 h-8 ${forecast.seasonalTrend === 'UP' ? 'text-green-600' : forecast.seasonalTrend === 'DOWN' ? 'text-red-600' : 'text-gray-600'}`} />
                <div>
                  <div className="font-semibold text-gray-900">
                    Seasonal Trend: {forecast.seasonalTrend === 'UP' ? '📈 Rising' : forecast.seasonalTrend === 'DOWN' ? '📉 Declining' : '➡️ Stable'}
                  </div>
                  <div className="text-sm text-gray-600 mt-1">
                    {forecast.seasonalTrend === 'UP' && 'Prices expected to rise - good time to hold'}
                    {forecast.seasonalTrend === 'DOWN' && 'Prices expected to fall - consider early sale'}
                    {forecast.seasonalTrend === 'STABLE' && 'Stable market conditions - consistent pricing'}
                  </div>
                </div>
              </div>
            </div>

            {/* Action Buttons */}
            <div className="flex flex-col md:flex-row gap-4">
              <button className="btn-primary flex-1">
                Find Aggregation Group
              </button>
              <button className="btn-secondary flex-1">
                Contact Buyers Directly
              </button>
              <button
                onClick={() => {
                  setForecast(null)
                  setShowForm(true)
                }}
                className="btn-secondary"
              >
                Add Another Harvest
              </button>
            </div>
          </div>
        )}

        {/* Feature Benefits */}
        {!showForm && !forecast && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-12">
            <div className="bg-white rounded-3xl p-6 text-center">
              <div className="w-16 h-16 bg-green-100 rounded-full flex items-center justify-center mx-auto mb-4">
                <TrendingUp className="w-8 h-8 text-green-600" />
              </div>
              <h3 className="font-bold text-gray-900 mb-2">AI Price Predictions</h3>
              <p className="text-sm text-gray-600">
                94% accurate forecasts using historical data, market trends, and real-time supply/demand
              </p>
            </div>

            <div className="bg-white rounded-3xl p-6 text-center">
              <div className="w-16 h-16 bg-purple-100 rounded-full flex items-center justify-center mx-auto mb-4">
                <Users className="w-8 h-8 text-purple-600" />
              </div>
              <h3 className="font-bold text-gray-900 mb-2">Collective Bargaining</h3>
              <p className="text-sm text-gray-600">
                Join forces with nearby farmers to increase bargaining power by 15-25%
              </p>
            </div>

            <div className="bg-white rounded-3xl p-6 text-center">
              <div className="w-16 h-16 bg-blue-100 rounded-full flex items-center justify-center mx-auto mb-4">
                <DollarSign className="w-8 h-8 text-blue-600" />
              </div>
              <h3 className="font-bold text-gray-900 mb-2">Direct to Buyers</h3>
              <p className="text-sm text-gray-600">
                Connect directly with distributors and retailers, reducing middlemen fees
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
