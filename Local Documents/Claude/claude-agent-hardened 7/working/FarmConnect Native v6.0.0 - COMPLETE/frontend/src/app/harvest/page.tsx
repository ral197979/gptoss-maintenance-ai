'use client'

import { useState } from 'react'
import { Calendar, TrendingUp, Users, DollarSign, CheckCircle, Clock } from 'lucide-react'
import { api } from '@/lib/api'

interface Forecast {
  predictedPrice: number;
  minPrice: number;
  maxPrice: number;
  confidence: number;
  bestSellDate: string;
  recommendations?: string[];
  bestMarkets?: string[];
  targetBuyers?: string[];
  seasonalTrend?: string;
}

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
    certifications: [] as string[]
  })
  const [forecast, setForecast] = useState<Forecast | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError('')

    try {
      const response = await api.harvests.create(formData)
      const data = response.data.data || response.data
      setForecast(data.forecast)
      setShowForm(false)
    } catch {
      setError('Failed to generate forecast. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="bg-white border-b border-gray-200 py-8 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto">
          <h1 className="text-2xl font-bold text-gray-900 mb-1">AI Harvest Forecasting</h1>
          <p className="text-gray-500">Maximize profits with data-driven selling decisions.</p>
        </div>
      </div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
        {error && (
          <div role="alert" className="mb-4 p-3 bg-red-50 border border-red-200 rounded-md text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-blue-50 rounded-md flex items-center justify-center">
                <TrendingUp className="w-5 h-5 text-blue-600" />
              </div>
              <div>
                <div className="text-xl font-bold text-gray-900">94%</div>
                <div className="text-xs text-gray-500">Forecast Accuracy</div>
              </div>
            </div>
          </div>

          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-blue-50 rounded-md flex items-center justify-center">
                <DollarSign className="w-5 h-5 text-blue-600" />
              </div>
              <div>
                <div className="text-xl font-bold text-gray-900">+23%</div>
                <div className="text-xs text-gray-500">Avg Price Increase</div>
              </div>
            </div>
          </div>

          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-blue-50 rounded-md flex items-center justify-center">
                <Users className="w-5 h-5 text-blue-600" />
              </div>
              <div>
                <div className="text-xl font-bold text-gray-900">1,247</div>
                <div className="text-xs text-gray-500">Active Farmers</div>
              </div>
            </div>
          </div>

          <div className="stat-card">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-blue-50 rounded-md flex items-center justify-center">
                <Clock className="w-5 h-5 text-blue-600" />
              </div>
              <div>
                <div className="text-xl font-bold text-gray-900">345</div>
                <div className="text-xs text-gray-500">Active Groups</div>
              </div>
            </div>
          </div>
        </div>

        {!showForm && !forecast && (
          <button
            onClick={() => setShowForm(true)}
            className="btn-primary mb-8"
          >
            + Add New Harvest
          </button>
        )}

        {showForm && (
          <div className="bg-white rounded-lg p-6 border border-gray-200 mb-8">
            <h2 className="text-lg font-semibold text-gray-900 mb-5">Enter Harvest Details</h2>

            <form onSubmit={handleSubmit} className="space-y-5">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                <div>
                  <label htmlFor="harvest-crop-type" className="block text-sm font-medium text-gray-700 mb-1">Crop Type *</label>
                  <select
                    id="harvest-crop-type"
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

                <div>
                  <label htmlFor="harvest-variety" className="block text-sm font-medium text-gray-700 mb-1">Variety (Optional)</label>
                  <input
                    id="harvest-variety"
                    type="text"
                    value={formData.cropVariety}
                    onChange={(e) => setFormData({...formData, cropVariety: e.target.value})}
                    placeholder="e.g., Cherry, Roma"
                    className="input-field"
                  />
                </div>

                <div>
                  <label htmlFor="harvest-quantity" className="block text-sm font-medium text-gray-700 mb-1">Expected Quantity *</label>
                  <div className="flex gap-2">
                    <input
                      id="harvest-quantity"
                      type="number"
                      required
                      min="1"
                      value={formData.quantity}
                      onChange={(e) => setFormData({...formData, quantity: e.target.value})}
                      placeholder="1000"
                      className="input-field flex-1"
                    />
                    <select
                      id="harvest-unit"
                      aria-label="Unit of measurement"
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

                <div>
                  <label htmlFor="harvest-date" className="block text-sm font-medium text-gray-700 mb-1">Expected Harvest Date *</label>
                  <input
                    id="harvest-date"
                    type="date"
                    required
                    value={formData.expectedDate}
                    onChange={(e) => setFormData({...formData, expectedDate: e.target.value})}
                    className="input-field"
                    min={new Date().toISOString().split('T')[0]}
                  />
                </div>

                <div>
                  <label htmlFor="harvest-location" className="block text-sm font-medium text-gray-700 mb-1">Farm Location *</label>
                  <input
                    id="harvest-location"
                    type="text"
                    required
                    value={formData.farmLocation}
                    onChange={(e) => setFormData({...formData, farmLocation: e.target.value})}
                    placeholder="City, State"
                    className="input-field"
                  />
                </div>

                <div>
                  <label htmlFor="harvest-quality" className="block text-sm font-medium text-gray-700 mb-1">Quality Grade</label>
                  <select
                    id="harvest-quality"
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

              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Certifications</label>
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
                        className="w-4 h-4 text-blue-600 rounded"
                      />
                      <span className="text-sm text-gray-700">{cert}</span>
                    </label>
                  ))}
                </div>
              </div>

              <div className="flex gap-3">
                <button type="submit" disabled={loading} className="btn-primary">
                  {loading ? 'Generating...' : 'Generate AI Forecast'}
                </button>
                <button type="button" onClick={() => setShowForm(false)} className="btn-secondary">
                  Cancel
                </button>
              </div>
            </form>
          </div>
        )}

        {forecast && (
          <div className="space-y-4">
            <div className="bg-blue-600 rounded-lg p-6 text-white">
              <h2 className="text-lg font-semibold mb-4">AI Price Forecast</h2>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
                <div>
                  <div className="text-sm text-blue-200 mb-1">Predicted Price</div>
                  <div className="text-3xl font-bold">${forecast.predictedPrice}</div>
                  <div className="text-sm text-blue-200 mt-1">per unit</div>
                </div>
                <div>
                  <div className="text-sm text-blue-200 mb-1">Price Range</div>
                  <div className="text-xl font-bold">${forecast.minPrice} - ${forecast.maxPrice}</div>
                  <div className="text-sm text-blue-200 mt-1">min-max estimate</div>
                </div>
                <div>
                  <div className="text-sm text-blue-200 mb-1">Confidence</div>
                  <div className="text-3xl font-bold">{forecast.confidence}%</div>
                  <div className="text-sm text-blue-200 mt-1">forecast accuracy</div>
                </div>
              </div>
              <div className="mt-5 pt-5 border-t border-blue-500">
                <div className="text-sm text-blue-200">Best Sell Date</div>
                <div className="text-lg font-semibold">{new Date(forecast.bestSellDate).toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' })}</div>
              </div>
            </div>

            {forecast.recommendations && (
              <div className="bg-white rounded-lg p-6 border border-gray-200">
                <h3 className="text-base font-semibold text-gray-900 mb-4">Recommendations</h3>
                <div className="space-y-2">
                  {forecast.recommendations.map((rec, index) => (
                    <div key={index} className="flex gap-3 p-3 bg-blue-50 rounded-md">
                      <CheckCircle className="w-4 h-4 text-blue-600 flex-shrink-0 mt-0.5" />
                      <p className="text-sm text-gray-700">{rec}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {forecast.bestMarkets && (
                <div className="bg-white rounded-lg p-5 border border-gray-200">
                  <h3 className="text-sm font-semibold text-gray-900 mb-3">Target Markets</h3>
                  <div className="space-y-2">
                    {forecast.bestMarkets.map((market, index) => (
                      <div key={index} className="flex items-center gap-3 p-2.5 bg-gray-50 rounded-md">
                        <div className="w-6 h-6 bg-blue-100 rounded-md flex items-center justify-center text-blue-600 font-semibold text-xs">
                          {index + 1}
                        </div>
                        <span className="text-sm text-gray-700">{market}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {forecast.targetBuyers && (
                <div className="bg-white rounded-lg p-5 border border-gray-200">
                  <h3 className="text-sm font-semibold text-gray-900 mb-3">Target Buyers</h3>
                  <div className="space-y-2">
                    {forecast.targetBuyers.map((buyer, index) => (
                      <div key={index} className="flex items-center gap-3 p-2.5 bg-gray-50 rounded-md">
                        <Users className="w-4 h-4 text-gray-500" />
                        <span className="text-sm text-gray-700">{buyer}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {forecast.seasonalTrend && (
              <div className="bg-white rounded-lg p-5 border border-gray-200">
                <h3 className="text-sm font-semibold text-gray-900 mb-3">Market Trend</h3>
                <div className="flex items-center gap-3 p-3 bg-gray-50 rounded-md">
                  <TrendingUp className={`w-5 h-5 ${forecast.seasonalTrend === 'UP' ? 'text-green-600' : forecast.seasonalTrend === 'DOWN' ? 'text-red-600' : 'text-gray-500'}`} />
                  <div>
                    <div className="font-medium text-sm text-gray-900">
                      {forecast.seasonalTrend === 'UP' ? 'Rising' : forecast.seasonalTrend === 'DOWN' ? 'Declining' : 'Stable'}
                    </div>
                    <div className="text-xs text-gray-500">
                      {forecast.seasonalTrend === 'UP' && 'Prices expected to rise - good time to hold'}
                      {forecast.seasonalTrend === 'DOWN' && 'Prices expected to fall - consider early sale'}
                      {forecast.seasonalTrend === 'STABLE' && 'Stable market conditions'}
                    </div>
                  </div>
                </div>
              </div>
            )}

            <div className="flex gap-3">
              <button className="btn-primary">Find Aggregation Group</button>
              <button className="btn-secondary">Contact Buyers</button>
              <button onClick={() => { setForecast(null); setShowForm(true) }} className="btn-secondary">
                New Forecast
              </button>
            </div>
          </div>
        )}

        {!showForm && !forecast && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-8">
            <div className="bg-white rounded-lg p-5 border border-gray-200">
              <TrendingUp className="w-6 h-6 text-blue-600 mb-3" />
              <h3 className="font-semibold text-sm text-gray-900 mb-1">AI Price Predictions</h3>
              <p className="text-sm text-gray-500">
                94% accurate forecasts using historical data, market trends, and supply/demand analysis.
              </p>
            </div>

            <div className="bg-white rounded-lg p-5 border border-gray-200">
              <Users className="w-6 h-6 text-blue-600 mb-3" />
              <h3 className="font-semibold text-sm text-gray-900 mb-1">Collective Bargaining</h3>
              <p className="text-sm text-gray-500">
                Join forces with nearby farmers to increase bargaining power by 15-25%.
              </p>
            </div>

            <div className="bg-white rounded-lg p-5 border border-gray-200">
              <DollarSign className="w-6 h-6 text-blue-600 mb-3" />
              <h3 className="font-semibold text-sm text-gray-900 mb-1">Direct to Buyers</h3>
              <p className="text-sm text-gray-500">
                Connect directly with distributors and retailers, reducing middlemen fees.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
