/**
 * AdminPushCampaignsPage - CoachConnect v5.7.0
 * Create, schedule, and manage push notification campaigns
 */

import React, { useState, useEffect } from 'react';
import { IoAddOutline, IoSendOutline, IoCalendarOutline, IoStatsChartOutline, IoTrashOutline, IoPeopleOutline } from 'react-icons/io5';
import api from '../../services/api';

const AdminPushCampaignsPage = () => {
  const [campaigns, setCampaigns] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);

  // Form state
  const [formData, setFormData] = useState({
    title: '',
    body: '',
    image_url: '',
    action_url: '',
    audience: 'all',
    segment_filters: {},
    schedule_type: 'immediate',
    scheduled_at: '',
    ab_test_enabled: false,
    ab_test_variants: []
  });

  useEffect(() => {
    loadCampaigns();
  }, []);

  const loadCampaigns = async () => {
    setLoading(true);
    try {
      const response = await api.get('/admin/push-campaigns');
      setCampaigns(response.data.campaigns || []);
    } catch (error) {
      console.error('Error loading campaigns:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateCampaign = async (e) => {
    e.preventDefault();

    try {
      const response = await api.post('/admin/push-campaigns', formData);

      if (response.data.success) {
        alert('Campaign created successfully!');
        setShowCreateModal(false);
        resetForm();
        loadCampaigns();
      }
    } catch (error) {
      console.error('Error creating campaign:', error);
      alert(`Failed to create campaign: ${error.response?.data?.error || error.message}`);
    }
  };

  const handleSendNow = async (campaignId) => {
    if (!confirm('Send this campaign now?')) {
      return;
    }

    try {
      const response = await api.post(`/admin/push-campaigns/${campaignId}/send`);

      if (response.data.success) {
        alert(`Campaign sent to ${response.data.recipients_count} recipients!`);
        loadCampaigns();
      }
    } catch (error) {
      console.error('Error sending campaign:', error);
      alert(`Failed to send: ${error.response?.data?.error || error.message}`);
    }
  };

  const handleSchedule = async (campaignId) => {
    try {
      const response = await api.post(`/admin/push-campaigns/${campaignId}/schedule`);

      if (response.data.success) {
        alert('Campaign scheduled successfully!');
        loadCampaigns();
      }
    } catch (error) {
      console.error('Error scheduling campaign:', error);
      alert(`Failed to schedule: ${error.response?.data?.error || error.message}`);
    }
  };

  const handleDelete = async (campaignId) => {
    if (!confirm('Delete this campaign?')) {
      return;
    }

    try {
      await api.delete(`/admin/push-campaigns/${campaignId}`);
      alert('Campaign deleted!');
      loadCampaigns();
    } catch (error) {
      console.error('Error deleting campaign:', error);
      alert(`Failed to delete: ${error.response?.data?.error || error.message}`);
    }
  };

  const resetForm = () => {
    setFormData({
      title: '',
      body: '',
      image_url: '',
      action_url: '',
      audience: 'all',
      segment_filters: {},
      schedule_type: 'immediate',
      scheduled_at: '',
      ab_test_enabled: false,
      ab_test_variants: []
    });
  };

  const getStatusBadge = (campaign) => {
    const badges = {
      draft: 'bg-gray-100 text-gray-800 dark:bg-gray-700 dark:text-gray-300',
      scheduled: 'bg-blue-100 text-blue-800 dark:bg-blue-900/20 dark:text-blue-300',
      sent: 'bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-300',
      failed: 'bg-red-100 text-red-800 dark:bg-red-900/20 dark:text-red-300'
    };

    return (
      <span className={`px-2 py-1 text-xs rounded-full ${badges[campaign.status] || badges.draft}`}>
        {campaign.status.charAt(0).toUpperCase() + campaign.status.slice(1)}
      </span>
    );
  };

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div>
            <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-2">Push Campaigns</h1>
            <p className="text-gray-600 dark:text-gray-400">Create and manage push notification campaigns</p>
          </div>
          <button
            onClick={() => setShowCreateModal(true)}
            className="flex items-center gap-2 px-4 py-2 bg-indigo-600 text-white rounded-lg hover:bg-indigo-700"
          >
            <IoAddOutline className="w-5 h-5" />
            New Campaign
          </button>
        </div>

        {/* Campaigns List */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow overflow-hidden">
          {loading ? (
            <div className="p-12 text-center">
              <p className="text-gray-600 dark:text-gray-400">Loading campaigns...</p>
            </div>
          ) : campaigns.length === 0 ? (
            <div className="p-12 text-center">
              <p className="text-gray-600 dark:text-gray-400">No campaigns yet. Create your first one!</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead className="bg-gray-50 dark:bg-gray-900">
                  <tr>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase">Campaign</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase">Audience</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase">Schedule</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase">Status</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase">Stats</th>
                    <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 dark:text-gray-400 uppercase">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-200 dark:divide-gray-700">
                  {campaigns.map((campaign) => (
                    <tr key={campaign.id} className="hover:bg-gray-50 dark:hover:bg-gray-700/50">
                      <td className="px-6 py-4">
                        <div>
                          <p className="font-semibold text-gray-900 dark:text-white">{campaign.title}</p>
                          <p className="text-sm text-gray-600 dark:text-gray-400 truncate max-w-xs">{campaign.body}</p>
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <div className="flex items-center gap-1 text-gray-600 dark:text-gray-400">
                          <IoPeopleOutline className="w-4 h-4" />
                          <span className="text-sm">{campaign.audience}</span>
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <div className="text-sm text-gray-600 dark:text-gray-400">
                          {campaign.scheduled_at 
                            ? new Date(campaign.scheduled_at).toLocaleString()
                            : 'Immediate'}
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        {getStatusBadge(campaign)}
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <div className="text-sm">
                          <p className="text-gray-900 dark:text-white">{campaign.sent_count || 0} sent</p>
                          <p className="text-gray-600 dark:text-gray-400">{campaign.opened_count || 0} opened</p>
                        </div>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-right">
                        <div className="flex items-center justify-end gap-2">
                          {campaign.status === 'draft' && (
                            <button
                              onClick={() => handleSendNow(campaign.id)}
                              className="text-green-600 hover:text-green-900 dark:text-green-400"
                              title="Send Now"
                            >
                              <IoSendOutline className="w-5 h-5" />
                            </button>
                          )}
                          {campaign.status === 'sent' && (
                            <button
                              className="text-indigo-600 hover:text-indigo-900 dark:text-indigo-400"
                              title="View Stats"
                            >
                              <IoStatsChartOutline className="w-5 h-5" />
                            </button>
                          )}
                          <button
                            onClick={() => handleDelete(campaign.id)}
                            className="text-red-600 hover:text-red-900 dark:text-red-400"
                            title="Delete"
                          >
                            <IoTrashOutline className="w-5 h-5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Create Modal */}
        {showCreateModal && (
          <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 p-4">
            <div className="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-2xl w-full max-h-[90vh] overflow-y-auto">
              <div className="p-6">
                <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">Create Push Campaign</h2>
                
                <form onSubmit={handleCreateCampaign} className="space-y-4">
                  {/* Title */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Notification Title
                    </label>
                    <input
                      type="text"
                      value={formData.title}
                      onChange={(e) => setFormData({ ...formData, title: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                      placeholder="New coaching tips available!"
                      maxLength={50}
                      required
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400 mt-1">{formData.title.length}/50</p>
                  </div>

                  {/* Body */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Message Body
                    </label>
                    <textarea
                      value={formData.body}
                      onChange={(e) => setFormData({ ...formData, body: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                      placeholder="Check out our latest coaching resources..."
                      rows={3}
                      maxLength={150}
                      required
                    />
                    <p className="text-xs text-gray-500 dark:text-gray-400 mt-1">{formData.body.length}/150</p>
                  </div>

                  {/* Image URL */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Image URL (Optional)
                    </label>
                    <input
                      type="url"
                      value={formData.image_url}
                      onChange={(e) => setFormData({ ...formData, image_url: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                      placeholder="https://example.com/image.jpg"
                    />
                  </div>

                  {/* Action URL */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Click Action URL (Optional)
                    </label>
                    <input
                      type="url"
                      value={formData.action_url}
                      onChange={(e) => setFormData({ ...formData, action_url: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                      placeholder="/listings or https://example.com"
                    />
                  </div>

                  {/* Audience */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Target Audience
                    </label>
                    <select
                      value={formData.audience}
                      onChange={(e) => setFormData({ ...formData, audience: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                    >
                      <option value="all">All Users</option>
                      <option value="coaches">Coaches Only</option>
                      <option value="clients">Clients Only</option>
                      <option value="active">Active Users (7 days)</option>
                      <option value="inactive">Inactive Users (30+ days)</option>
                    </select>
                  </div>

                  {/* Schedule Type */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Send Schedule
                    </label>
                    <select
                      value={formData.schedule_type}
                      onChange={(e) => setFormData({ ...formData, schedule_type: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                    >
                      <option value="immediate">Send Immediately</option>
                      <option value="scheduled">Schedule for Later</option>
                    </select>
                  </div>

                  {/* Scheduled Time */}
                  {formData.schedule_type === 'scheduled' && (
                    <div>
                      <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                        Schedule Date & Time
                      </label>
                      <input
                        type="datetime-local"
                        value={formData.scheduled_at}
                        onChange={(e) => setFormData({ ...formData, scheduled_at: e.target.value })}
                        className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                        required={formData.schedule_type === 'scheduled'}
                      />
                    </div>
                  )}

                  {/* Preview */}
                  <div className="border-t border-gray-200 dark:border-gray-700 pt-4">
                    <p className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">Preview</p>
                    <div className="bg-gray-50 dark:bg-gray-900 rounded-lg p-4 border border-gray-200 dark:border-gray-700">
                      {formData.image_url && (
                        <img 
                          src={formData.image_url} 
                          alt="Preview" 
                          className="w-full h-32 object-cover rounded mb-2"
                          onError={(e) => e.target.style.display = 'none'}
                        />
                      )}
                      <p className="font-semibold text-gray-900 dark:text-white">{formData.title || 'Notification Title'}</p>
                      <p className="text-sm text-gray-600 dark:text-gray-400">{formData.body || 'Message body appears here...'}</p>
                    </div>
                  </div>

                  {/* Buttons */}
                  <div className="flex gap-3 pt-4">
                    <button
                      type="submit"
                      className="flex-1 bg-indigo-600 hover:bg-indigo-700 text-white px-6 py-3 rounded-lg font-semibold"
                    >
                      {formData.schedule_type === 'immediate' ? 'Create & Send' : 'Create & Schedule'}
                    </button>
                    <button
                      type="button"
                      onClick={() => { setShowCreateModal(false); resetForm(); }}
                      className="flex-1 bg-gray-200 dark:bg-gray-700 text-gray-700 dark:text-gray-200 px-6 py-3 rounded-lg font-semibold hover:bg-gray-300 dark:hover:bg-gray-600"
                    >
                      Cancel
                    </button>
                  </div>
                </form>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default AdminPushCampaignsPage;
