/**
 * TranscriptViewer - Display Session Transcriptions
 * CoachConnect v6.0.0
 */

import React, { useState } from 'react';
import { Search, Download, Copy, Check } from 'lucide-react';

export const TranscriptViewer = ({ transcription }) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(transcription.text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const highlightText = (text) => {
    if (!searchTerm) return text;
    const parts = text.split(new RegExp(`(${searchTerm})`, 'gi'));
    return parts.map((part, i) => 
      part.toLowerCase() === searchTerm.toLowerCase() ? 
        <mark key={i} className="bg-yellow-200 dark:bg-yellow-900">{part}</mark> : part
    );
  };

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
      <div className="flex items-center justify-between mb-6">
        <h3 className="text-xl font-bold text-gray-900 dark:text-white">Transcription</h3>
        <div className="flex gap-2">
          <button onClick={handleCopy} className="p-2 hover:bg-gray-100 dark:hover:bg-gray-700 rounded">
            {copied ? <Check className="w-5 h-5 text-green-500" /> : <Copy className="w-5 h-5" />}
          </button>
          <button className="p-2 hover:bg-gray-100 dark:hover:bg-gray-700 rounded">
            <Download className="w-5 h-5" />
          </button>
        </div>
      </div>

      <div className="relative mb-4">
        <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 w-5 h-5 text-gray-400" />
        <input
          type="text"
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          placeholder="Search transcript..."
          className="w-full pl-10 pr-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600"
        />
      </div>

      <div className="prose dark:prose-invert max-w-none">
        {transcription.segments ? (
          transcription.segments.map((segment, i) => (
            <div key={i} className="mb-4 p-3 bg-gray-50 dark:bg-gray-700 rounded">
              <div className="text-xs text-gray-500 dark:text-gray-400 mb-1">
                {new Date(segment.start * 1000).toISOString().substr(11, 8)}
              </div>
              <p className="text-gray-900 dark:text-white">{highlightText(segment.text)}</p>
            </div>
          ))
        ) : (
          <p className="text-gray-900 dark:text-white whitespace-pre-wrap">
            {highlightText(transcription.text)}
          </p>
        )}
      </div>
    </div>
  );
};

/**
 * ZoomMeetingCard - Display Zoom Meeting Details
 * CoachConnect v6.0.0
 */

import { Video, ExternalLink, Trash2, Calendar } from 'lucide-react';

export const ZoomMeetingCard = ({ meeting, onDelete }) => {
  const handleJoin = () => {
    window.open(meeting.join_url, '_blank');
  };

  const handleStart = () => {
    window.open(meeting.start_url, '_blank');
  };

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6 border dark:border-gray-700">
      <div className="flex items-start justify-between mb-4">
        <div className="flex items-center gap-3">
          <div className="w-12 h-12 bg-blue-100 dark:bg-blue-900/20 rounded-lg flex items-center justify-center">
            <Video className="w-6 h-6 text-blue-600 dark:text-blue-400" />
          </div>
          <div>
            <h4 className="font-semibold text-gray-900 dark:text-white">{meeting.topic}</h4>
            <p className="text-sm text-gray-500 dark:text-gray-400">
              {meeting.duration} minutes
            </p>
          </div>
        </div>
        <button
          onClick={() => onDelete && onDelete(meeting.id)}
          className="p-2 hover:bg-red-50 dark:hover:bg-red-900/20 rounded"
        >
          <Trash2 className="w-5 h-5 text-red-500" />
        </button>
      </div>

      {meeting.start_time && (
        <div className="flex items-center gap-2 text-sm text-gray-600 dark:text-gray-400 mb-4">
          <Calendar className="w-4 h-4" />
          <span>{new Date(meeting.start_time).toLocaleString()}</span>
        </div>
      )}

      <div className="flex gap-2">
        <button
          onClick={handleJoin}
          className="flex-1 px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 flex items-center justify-center gap-2"
        >
          <ExternalLink className="w-4 h-4" />
          Join Meeting
        </button>
        {meeting.start_url && (
          <button
            onClick={handleStart}
            className="flex-1 px-4 py-2 border border-blue-500 text-blue-500 rounded-lg hover:bg-blue-50 dark:hover:bg-blue-900/20"
          >
            Start as Host
          </button>
        )}
      </div>

      {meeting.meeting_password && (
        <div className="mt-4 p-3 bg-gray-50 dark:bg-gray-700 rounded">
          <p className="text-xs text-gray-500 dark:text-gray-400 mb-1">Meeting Password:</p>
          <p className="font-mono text-sm font-semibold">{meeting.meeting_password}</p>
        </div>
      )}
    </div>
  );
};

export default { TranscriptViewer, ZoomMeetingCard };
