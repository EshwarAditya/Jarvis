import React from "react";
import { CameraIcon, StopIcon } from "./icons";

interface CameraPanelProps {
  active: boolean;
  videoRef: React.RefObject<HTMLVideoElement>;
  onStart: () => void;
  onStop: () => void;
  onAnalyze: () => void;
  analyzing: boolean;
  visionSummary: string | null;
  error: string | null;
}

export function CameraPanel({
  active,
  videoRef,
  onStart,
  onStop,
  onAnalyze,
  analyzing,
  visionSummary,
  error,
}: CameraPanelProps) {
  return (
    <div className="camera-card">
      <div className="camera-header">
        <span className="camera-title">
          <CameraIcon /> Visual Lens
        </span>
        {active && (
          <button
            type="button"
            className="camera-stop-btn"
            onClick={onStop}
            title="Stop Camera"
            aria-label="Stop Camera"
          >
            <StopIcon /> Stop
          </button>
        )}
      </div>

      <div className="camera-preview-container">
        {active ? (
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className="camera-video-stream"
          />
        ) : (
          <div className="camera-placeholder">
            <p>Camera is currently off.</p>
            <button
              type="button"
              className="camera-start-btn"
              onClick={onStart}
            >
              Start Camera
            </button>
          </div>
        )}
      </div>

      {active && (
        <div className="camera-actions">
          <button
            type="button"
            className="camera-analyze-btn"
            onClick={onAnalyze}
            disabled={analyzing}
          >
            {analyzing ? "Analyzing visual scene…" : "Capture Frame & Analyze"}
          </button>
          <button
            type="button"
            className="camera-stop-btn"
            onClick={onStop}
          >
            Stop Camera
          </button>
        </div>
      )}

      {visionSummary && (
        <div className="camera-vision-result" aria-live="polite">
          <span className="camera-vision-tag">Insight:</span>
          <p>{visionSummary}</p>
        </div>
      )}

      {error && (
        <div className="camera-error" role="alert">
          {error}
        </div>
      )}
    </div>
  );
}
