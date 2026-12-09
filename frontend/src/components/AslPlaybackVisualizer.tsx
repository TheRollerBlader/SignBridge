import React, { useEffect, useMemo, useState } from 'react';
import type { SpeechToSignPlaybackPlan, SpeechToSignTimelineItem } from '../lib/aslPlaybackSchema';
import { samplePlaybackPlanPose } from '../lib/aslPoseInterpolator';
import type { Landmark3D } from '../lib/gestureSmoothing';
import {
  DEFAULT_CAMERA_ORBIT,
  FINGERTIP_INDICES,
  HAND_BONE_CONNECTIONS,
  projectLandmarks3D,
} from '../lib/hand3DProjection';

export interface AslPlaybackVisualizerProps {
  readonly plan: SpeechToSignPlaybackPlan;
  readonly initialTimeMs?: number;
  readonly playbackRate?: number;
  readonly defaultCoarticulationBlend?: boolean;
  readonly onTimeChange?: (timeMs: number) => void;
  readonly onSelectItem?: (item: SpeechToSignTimelineItem) => void;
  readonly className?: string;
}

const SVG_WIDTH = 260;
const SVG_HEIGHT = 210;
const PLAYBACK_CAMERA = { ...DEFAULT_CAMERA_ORBIT, yaw: 0.18, pitch: -0.1, zoom: 210 };

function landmarks63To3D(landmarks63: readonly number[]): Landmark3D[] {
  const points: Landmark3D[] = [];
  for (let i = 0; i < 21; i++) {
    const base = i * 3;
    points.push({
      x: landmarks63[base] ?? 0,
      y: landmarks63[base + 1] ?? 0,
      z: landmarks63[base + 2] ?? 0,
      visibility: 1,
    });
  }
  return points;
}

function hasNonZeroPose(landmarks63: readonly number[]): boolean {
  return landmarks63.some((v) => Math.abs(v) > 1e-6);
}

function formatTimeMs(ms: number): string {
  const safe = Math.max(0, ms);
  return `${(safe / 1000).toFixed(2)}s`;
}

export const AslPlaybackVisualizer: React.FC<AslPlaybackVisualizerProps> = ({
  plan,
  initialTimeMs = 0,
  playbackRate = 1,
  defaultCoarticulationBlend = true,
  onTimeChange,
  onSelectItem,
  className = '',
}) => {
  const safeDuration = Math.max(0, plan.totalDurationMs);
  const clampedInitial = Math.min(safeDuration, Math.max(0, initialTimeMs));
  const [rawTimeMs, setCurrentTimeMs] = useState<number>(clampedInitial);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [coarticulationBlend, setCoarticulationBlend] = useState<boolean>(
    defaultCoarticulationBlend
  );

  const currentTimeMs = Math.min(safeDuration, Math.max(0, rawTimeMs));

  useEffect(() => {
    if (!isPlaying || safeDuration <= 0) return;
    let rafId = 0;
    let lastTs = performance.now();
    const rate = playbackRate > 0 ? playbackRate : 1;

    const tick = (now: number) => {
      const dt = Math.max(0, now - lastTs) * rate;
      lastTs = now;
      setCurrentTimeMs((prev) => {
        const next = prev + dt;
        if (next >= safeDuration) {
          setIsPlaying(false);
          onTimeChange?.(safeDuration);
          return safeDuration;
        }
        onTimeChange?.(next);
        return next;
      });
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, playbackRate, safeDuration, onTimeChange]);

  const pose = useMemo(
    () => samplePlaybackPlanPose(plan, currentTimeMs, { coarticulationBlend }),
    [plan, currentTimeMs, coarticulationBlend]
  );

  const projectedPoints = useMemo(() => {
    if (!hasNonZeroPose(pose.landmarks63)) return [];
    const lm3d = landmarks63To3D(pose.landmarks63);
    return projectLandmarks3D(lm3d, SVG_WIDTH, SVG_HEIGHT, PLAYBACK_CAMERA);
  }, [pose.landmarks63]);

  const handleSeek = (nextMs: number) => {
    const clamped = Math.min(safeDuration, Math.max(0, nextMs));
    setCurrentTimeMs(clamped);
    onTimeChange?.(clamped);
  };

  const handleTogglePlay = () => {
    if (safeDuration <= 0) return;
    if (!isPlaying && currentTimeMs >= safeDuration) {
      handleSeek(0);
    }
    setIsPlaying((prev) => !prev);
  };

  const handleReset = () => {
    setIsPlaying(false);
    handleSeek(0);
  };

  const handleJumpToItem = (item: SpeechToSignTimelineItem) => {
    setIsPlaying(false);
    handleSeek(item.startMs);
    onSelectItem?.(item);
  };

  const activeGlossLabel = pose.activeGloss
    ? pose.activeGloss
    : pose.isTransitioning
      ? 'CO-ARTICULATION'
      : 'REST';

  return (
    <section
      role="region"
      aria-label="Speech to ASL Playback Visualizer"
      className={`rounded-xl border border-slate-800 bg-slate-950/85 p-4 text-slate-200 shadow-xl backdrop-blur-md ${className}`}
    >
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                isPlaying
                  ? 'bg-emerald-400'
                  : pose.isTransitioning
                    ? 'bg-amber-400'
                    : 'bg-cyan-400'
              }`}
              aria-hidden="true"
            />
            <h3 className="text-xs font-mono uppercase tracking-wider text-cyan-300">
              Speech-to-ASL Avatar Playback
            </h3>
            <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[10px] font-mono text-slate-400">
              {plan.fps} FPS
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-300">
            {plan.sourceTranscript ? `"${plan.sourceTranscript}"` : 'No English transcript provided'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            data-testid="active-gloss-badge"
            className={`rounded-md border px-2 py-0.5 text-[11px] font-mono ${
              pose.isTransitioning
                ? 'border-amber-500/40 bg-amber-500/15 text-amber-200'
                : 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200'
            }`}
          >
            {activeGlossLabel}
          </span>
          <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] font-mono text-slate-300">
            NMM: {pose.nonManual}
          </span>
        </div>
      </header>

      <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-[260px_1fr]">
        <div className="flex flex-col items-center justify-center rounded-lg border border-slate-800/80 bg-slate-900/70 p-2">
          <svg
            viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
            className="h-48 w-full max-w-[260px]"
            role="img"
            aria-label={`ASL avatar hand pose for ${activeGlossLabel}`}
          >
            <rect width={SVG_WIDTH} height={SVG_HEIGHT} rx={8} fill="#090d16" />
            {projectedPoints.length === 21 ? (
              <g>
                {HAND_BONE_CONNECTIONS.map(([fromIdx, toIdx]) => {
                  const a = projectedPoints[fromIdx];
                  const b = projectedPoints[toIdx];
                  if (!a || !b) return null;
                  return (
                    <line
                      key={`${fromIdx}-${toIdx}`}
                      x1={a.x.toFixed(1)}
                      y1={a.y.toFixed(1)}
                      x2={b.x.toFixed(1)}
                      y2={b.y.toFixed(1)}
                      stroke={pose.isTransitioning ? '#fbbf24' : '#22d3ee'}
                      strokeWidth={2.2}
                      strokeLinecap="round"
                      opacity={0.85}
                    />
                  );
                })}
                {projectedPoints.map((pt) => {
                  const isTip = FINGERTIP_INDICES.includes(pt.landmarkIndex);
                  return (
                    <circle
                      key={pt.landmarkIndex}
                      cx={pt.x.toFixed(1)}
                      cy={pt.y.toFixed(1)}
                      r={isTip ? 4.2 : 2.8}
                      fill={isTip ? '#34d399' : '#e2e8f0'}
                    />
                  );
                })}
              </g>
            ) : (
              <text
                x={SVG_WIDTH / 2}
                y={SVG_HEIGHT / 2}
                textAnchor="middle"
                fill="#64748b"
                fontSize={11}
                fontFamily="monospace"
              >
                Neutral Rest Pose
              </text>
            )}
          </svg>
        </div>

        <div className="flex flex-col justify-between gap-3">
          <div className="rounded-lg border border-slate-800/80 bg-slate-900/60 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleTogglePlay}
                  disabled={safeDuration <= 0}
                  className="rounded-md border border-cyan-500/40 bg-cyan-500/20 px-3 py-1 text-xs font-medium text-cyan-200 transition-colors hover:bg-cyan-500/30 disabled:opacity-40"
                >
                  {isPlaying ? 'Pause' : 'Play'}
                </button>
                <button
                  type="button"
                  onClick={handleReset}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-300 transition-colors hover:text-white"
                >
                  Reset
                </button>
              </div>

              <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  checked={coarticulationBlend}
                  onChange={(e) => setCoarticulationBlend(e.target.checked)}
                  className="accent-cyan-400"
                />
                Co-articulation blend
              </label>
            </div>

            <div className="mt-3">
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                <span>Timeline Scrubber</span>
                <span>
                  {formatTimeMs(currentTimeMs)} / {formatTimeMs(safeDuration)}
                </span>
              </div>
              <input
                type="range"
                aria-label="ASL playback timeline scrubber"
                min={0}
                max={Math.max(1, safeDuration)}
                step={10}
                value={currentTimeMs}
                disabled={safeDuration <= 0}
                onChange={(e) => {
                  setIsPlaying(false);
                  handleSeek(Number(e.target.value));
                }}
                className="mt-1.5 w-full accent-cyan-400"
              />
            </div>
          </div>

          <div className="rounded-lg border border-slate-800/80 bg-slate-900/60 p-3">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span>Scheduled Gloss Sequence ({plan.items.length})</span>
              {plan.missingGlosses.length > 0 ? (
                <span className="font-mono text-amber-300">
                  {plan.missingGlosses.length} fingerspell fallback
                </span>
              ) : (
                <span className="font-mono text-emerald-300">All cached</span>
              )}
            </div>

            {plan.items.length === 0 ? (
              <p className="mt-2 text-xs text-slate-500">
                No gloss tokens scheduled in this playback plan.
              </p>
            ) : (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {plan.items.map((item, idx) => {
                  const isActive = idx === pose.itemIndex;
                  const isFallback = item.source === 'fingerspell_fallback';
                  return (
                    <button
                      key={`${item.token.id}-${idx}`}
                      type="button"
                      onClick={() => handleJumpToItem(item)}
                      aria-pressed={isActive}
                      className={`rounded-md border px-2 py-1 text-left text-[11px] font-mono transition-colors ${
                        isActive
                          ? 'border-cyan-400 bg-cyan-500/20 text-white'
                          : isFallback
                            ? 'border-amber-500/40 bg-amber-500/10 text-amber-200 hover:bg-amber-500/20'
                            : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600'
                      }`}
                    >
                      <span>{item.token.gloss}</span>
                      <span className="ml-1.5 text-[10px] opacity-75">
                        {formatTimeMs(item.startMs)}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
