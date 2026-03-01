/**
 * VideoRecorder Component
 * CoachConnect v6.0.0
 * 
 * Complete video recording interface with camera/screen capture
 */

import React, { useState, useRef, useEffect } from 'react';
import { Video, Square, Pause, Play, Monitor, Camera, Upload, X } from 'lucide-react';
import videoAPI from '../../services/videoAPI';

const VideoRecorder = ({ sessionId, onComplete }) => {
  const [recording, setRecording] = useState(false);
  const [paused, setPaused] = useState(false);
  const [recordingTime, setRecordingTime] = useState(0);
  const [stream, setStream] = useState(null);
  const [recordingType, setRecordingType] = useState('camera'); // 'camera', 'screen', 'both'
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  
  const videoRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);

  useEffect(() => {
    return () => {
      stopRecording();
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
    };
  }, []);

  const startCamera = async () => {
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
        audio: true
      });
      setStream(mediaStream);
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
      }
      return mediaStream;
    } catch (err) {
      console.error('Camera access error:', err);
      alert('Could not access camera. Please check permissions.');
      return null;
    }
  };

  const startScreenShare = async () => {
    try {
      const screenStream = await navigator.mediaDevices.getDisplayMedia({
        video: { width: 1920, height: 1080 },
        audio: true
      });
      setStream(screenStream);
      if (videoRef.current) {
        videoRef.current.srcObject = screenStream;
      }
      return screenStream;
    } catch (err) {
      console.error('Screen share error:', err);
      alert('Could not share screen. Please check permissions.');
      return null;
    }
  };

  const startRecording = async (type = 'camera') => {
    let mediaStream;
    
    if (type === 'camera') {
      mediaStream = await startCamera();
    } else if (type === 'screen') {
      mediaStream = await startScreenShare();
    }
    
    if (!mediaStream) return;
    
    setRecordingType(type);
    chunksRef.current = [];
    
    const mediaRecorder = new MediaRecorder(mediaStream, {
      mimeType: 'video/webm;codecs=vp9'
    });
    
    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        chunksRef.current.push(event.data);
      }
    };
    
    mediaRecorder.onstop = handleRecordingStop;
    
    mediaRecorder.start(1000); // Collect data every second
    mediaRecorderRef.current = mediaRecorder;
    setRecording(true);
    
    // Start timer
    timerRef.current = setInterval(() => {
      setRecordingTime(prev => prev + 1);
    }, 1000);
  };

  const pauseRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      mediaRecorderRef.current.pause();
      setPaused(true);
      if (timerRef.current) clearInterval(timerRef.current);
    }
  };

  const resumeRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'paused') {
      mediaRecorderRef.current.resume();
      setPaused(false);
      timerRef.current = setInterval(() => {
        setRecordingTime(prev => prev + 1);
      }, 1000);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    if (timerRef.current) {
      clearInterval(timerRef.current);
    }
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
    }
    setRecording(false);
    setPaused(false);
  };

  const handleRecordingStop = async () => {
    const blob = new Blob(chunksRef.current, { type: 'video/webm' });
    const file = new File([blob], `recording_${Date.now()}.webm`, { type: 'video/webm' });
    
    // Upload
    setUploading(true);
    try {
      const result = await videoAPI.uploadVideo(
        file,
        sessionId,
        `Session Recording - ${new Date().toLocaleString()}`,
        `Recorded on ${new Date().toLocaleDateString()}`,
        recordingType,
        (progress) => setUploadProgress(progress)
      );
      
      alert('Video uploaded successfully!');
      setRecordingTime(0);
      onComplete && onComplete(result.video);
    } catch (err) {
      console.error('Upload error:', err);
      alert('Failed to upload video');
    } finally {
      setUploading(false);
      setUploadProgress(0);
    }
  };

  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg shadow-lg p-6">
      <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
        Record Session
      </h2>

      {/* Video Preview */}
      <div className="relative bg-black rounded-lg overflow-hidden mb-6" style={{ aspectRatio: '16/9' }}>
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          className="w-full h-full object-contain"
        />
        
        {/* Recording Indicator */}
        {recording && (
          <div className="absolute top-4 left-4 flex items-center gap-2 bg-red-500 text-white px-3 py-1 rounded-full">
            <div className="w-3 h-3 bg-white rounded-full animate-pulse"></div>
            <span className="font-mono">{formatTime(recordingTime)}</span>
          </div>
        )}

        {/* No Stream Message */}
        {!stream && !recording && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="text-center text-white">
              <Video className="w-16 h-16 mx-auto mb-4 opacity-50" />
              <p className="text-lg">Select recording type to start</p>
            </div>
          </div>
        )}
      </div>

      {/* Controls */}
      {!recording && !uploading && (
        <div className="grid grid-cols-2 gap-4 mb-4">
          <button
            onClick={() => startRecording('camera')}
            className="flex items-center justify-center gap-2 px-6 py-3 bg-blue-500 text-white rounded-lg hover:bg-blue-600 transition-colors"
          >
            <Camera className="w-5 h-5" />
            Record Camera
          </button>
          <button
            onClick={() => startRecording('screen')}
            className="flex items-center justify-center gap-2 px-6 py-3 bg-purple-500 text-white rounded-lg hover:bg-purple-600 transition-colors"
          >
            <Monitor className="w-5 h-5" />
            Record Screen
          </button>
        </div>
      )}

      {/* Recording Controls */}
      {recording && !uploading && (
        <div className="flex items-center justify-center gap-4">
          {!paused ? (
            <button
              onClick={pauseRecording}
              className="flex items-center gap-2 px-6 py-3 bg-yellow-500 text-white rounded-lg hover:bg-yellow-600"
            >
              <Pause className="w-5 h-5" />
              Pause
            </button>
          ) : (
            <button
              onClick={resumeRecording}
              className="flex items-center gap-2 px-6 py-3 bg-green-500 text-white rounded-lg hover:bg-green-600"
            >
              <Play className="w-5 h-5" />
              Resume
            </button>
          )}
          
          <button
            onClick={stopRecording}
            className="flex items-center gap-2 px-6 py-3 bg-red-500 text-white rounded-lg hover:bg-red-600"
          >
            <Square className="w-5 h-5" />
            Stop & Upload
          </button>
        </div>
      )}

      {/* Uploading Progress */}
      {uploading && (
        <div className="text-center">
          <Upload className="w-12 h-12 mx-auto mb-4 text-blue-500 animate-pulse" />
          <p className="text-lg font-semibold text-gray-900 dark:text-white mb-2">
            Uploading Video...
          </p>
          <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-4 mb-2">
            <div
              className="bg-blue-500 h-4 rounded-full transition-all duration-300"
              style={{ width: `${uploadProgress}%` }}
            ></div>
          </div>
          <p className="text-sm text-gray-600 dark:text-gray-400">
            {uploadProgress}% complete
          </p>
        </div>
      )}
    </div>
  );
};

export default VideoRecorder;
