import React, { useState, useRef, useEffect } from 'react';
import { Camera, StopCircle, AlertCircle, User, Clock } from 'lucide-react';

const FaceRecognitionStream = () => {
  const [streaming, setStreaming] = useState(false);
  const [identifiedFaces, setIdentifiedFaces] = useState({});
  const [error, setError] = useState('');
  const [apiUrl, setApiUrl] = useState('http://localhost:8000');
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const intervalRef = useRef(null);

  // Clean up expired identifications (older than 5 minutes)
  useEffect(() => {
    const cleanupInterval = setInterval(() => {
      const now = Date.now();
      setIdentifiedFaces(prev => {
        const updated = { ...prev };
        let changed = false;
        
        Object.keys(updated).forEach(personId => {
          if (now - updated[personId].timestamp > 5 * 60 * 1000) {
            delete updated[personId];
            changed = true;
          }
        });
        
        return changed ? updated : prev;
      });
    }, 10000); // Check every 10 seconds

    return () => clearInterval(cleanupInterval);
  }, []);

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        streamRef.current = stream;
        setStreaming(true);
        setError('');
        
        // Start face recognition loop
        intervalRef.current = setInterval(captureAndIdentify, 2000); // Every 2 seconds
      }
    } catch (err) {
      setError('Failed to access camera: ' + err.message);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    
    setStreaming(false);
  };

  const captureAndIdentify = async () => {
    if (!videoRef.current || !canvasRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');

    // Set canvas size to match video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    // Draw current video frame to canvas
    context.drawImage(video, 0, 0);

    // Convert canvas to blob
    canvas.toBlob(async (blob) => {
      if (!blob) return;

      try {
        const formData = new FormData();
        formData.append('file', blob, 'frame.jpg');

        const response = await fetch(`${apiUrl}/identify`, {
          method: 'POST',
          body: formData
        });

        const result = await response.json();

        if (result.identified && result.person_id) {
          const now = Date.now();
          setIdentifiedFaces(prev => ({
            ...prev,
            [result.person_id]: {
              confidence: result.confidence,
              timestamp: now,
              lastSeen: now
            }
          }));
        }
      } catch (err) {
        console.error('Identification error:', err);
      }
    }, 'image/jpeg', 0.8);
  };

  const formatTimeRemaining = (timestamp) => {
    const elapsed = Date.now() - timestamp;
    const remaining = Math.max(0, 5 * 60 * 1000 - elapsed);
    const minutes = Math.floor(remaining / 60000);
    const seconds = Math.floor((remaining % 60000) / 1000);
    return `${minutes}:${seconds.toString().padStart(2, '0')}`;
  };

  const formatLastSeen = (timestamp) => {
    const seconds = Math.floor((Date.now() - timestamp) / 1000);
    if (seconds < 60) return `${seconds}s ago`;
    const minutes = Math.floor(seconds / 60);
    return `${minutes}m ago`;
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 to-slate-800 p-6">
      <div className="max-w-6xl mx-auto">
        <div className="bg-white rounded-lg shadow-2xl overflow-hidden">
          {/* Header */}
          <div className="bg-gradient-to-r from-blue-600 to-blue-700 p-6">
            <h1 className="text-3xl font-bold text-white flex items-center gap-3">
              <Camera className="w-8 h-8" />
              Real-Time Face Recognition
            </h1>
            <p className="text-blue-100 mt-2">
              Identifies faces and marks them for 5 minutes
            </p>
          </div>

          <div className="p-6">
            {/* API Configuration */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                API URL
              </label>
              <input
                type="text"
                value={apiUrl}
                onChange={(e) => setApiUrl(e.target.value)}
                disabled={streaming}
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent disabled:bg-gray-100"
                placeholder="http://localhost:8000"
              />
            </div>

            {/* Error Display */}
            {error && (
              <div className="mb-6 bg-red-50 border border-red-200 rounded-lg p-4 flex items-start gap-3">
                <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
                <p className="text-red-700">{error}</p>
              </div>
            )}

            <div className="grid md:grid-cols-2 gap-6">
              {/* Video Feed */}
              <div>
                <div className="bg-black rounded-lg overflow-hidden aspect-video relative">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="w-full h-full object-cover"
                  />
                  {!streaming && (
                    <div className="absolute inset-0 flex items-center justify-center bg-gray-900">
                      <Camera className="w-16 h-16 text-gray-600" />
                    </div>
                  )}
                  {streaming && (
                    <div className="absolute top-4 right-4">
                      <div className="bg-red-500 text-white px-3 py-1 rounded-full text-sm font-medium flex items-center gap-2">
                        <span className="w-2 h-2 bg-white rounded-full animate-pulse"></span>
                        LIVE
                      </div>
                    </div>
                  )}
                </div>

                {/* Controls */}
                <div className="mt-4 flex gap-3">
                  {!streaming ? (
                    <button
                      onClick={startCamera}
                      className="flex-1 bg-blue-600 hover:bg-blue-700 text-white font-semibold py-3 px-6 rounded-lg flex items-center justify-center gap-2 transition-colors"
                    >
                      <Camera className="w-5 h-5" />
                      Start Camera
                    </button>
                  ) : (
                    <button
                      onClick={stopCamera}
                      className="flex-1 bg-red-600 hover:bg-red-700 text-white font-semibold py-3 px-6 rounded-lg flex items-center justify-center gap-2 transition-colors"
                    >
                      <StopCircle className="w-5 h-5" />
                      Stop Camera
                    </button>
                  )}
                </div>
              </div>

              {/* Identified Faces */}
              <div>
                <h2 className="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
                  <User className="w-5 h-5" />
                  Identified Faces ({Object.keys(identifiedFaces).length})
                </h2>
                
                <div className="space-y-3 max-h-96 overflow-y-auto">
                  {Object.keys(identifiedFaces).length === 0 ? (
                    <div className="text-center py-12 text-gray-400">
                      <User className="w-12 h-12 mx-auto mb-3 opacity-50" />
                      <p>No faces identified yet</p>
                    </div>
                  ) : (
                    Object.entries(identifiedFaces).map(([personId, data]) => (
                      <div
                        key={personId}
                        className="bg-gradient-to-r from-green-50 to-emerald-50 border border-green-200 rounded-lg p-4 shadow-sm"
                      >
                        <div className="flex items-start justify-between">
                          <div className="flex-1">
                            <h3 className="font-bold text-gray-800 text-lg flex items-center gap-2">
                              <User className="w-5 h-5 text-green-600" />
                              {personId}
                            </h3>
                            <div className="mt-2 space-y-1 text-sm">
                              <p className="text-gray-600">
                                Confidence: <span className="font-semibold text-green-700">{data.confidence}%</span>
                              </p>
                              <p className="text-gray-600">
                                Last seen: <span className="font-semibold">{formatLastSeen(data.lastSeen)}</span>
                              </p>
                            </div>
                          </div>
                          <div className="text-right">
                            <div className="flex items-center gap-1 text-orange-600 font-semibold">
                              <Clock className="w-4 h-4" />
                              <span className="text-lg">{formatTimeRemaining(data.timestamp)}</span>
                            </div>
                            <p className="text-xs text-gray-500 mt-1">remaining</p>
                          </div>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>

            {/* Hidden canvas for frame capture */}
            <canvas ref={canvasRef} className="hidden" />
          </div>

          {/* Footer */}
          <div className="bg-gray-50 px-6 py-4 border-t">
            <p className="text-sm text-gray-600">
              💡 Tip: Make sure your FastAPI backend is running at the configured URL. 
              Faces are automatically identified every 2 seconds and marked for 5 minutes.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default FaceRecognitionStream;