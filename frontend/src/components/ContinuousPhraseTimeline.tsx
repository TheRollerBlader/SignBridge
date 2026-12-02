import React, { useMemo } from 'react';
import {
  DEFAULT_TEMPORAL_WINDOW_CONFIG,
  type ContinuousSignSegment,
  type PhraseAssemblyState,
} from '../lib/temporalSequenceSchema';

export interface ContinuousPhraseTimelineProps {
  readonly state: PhraseAssemblyState;
  readonly motionEnergy?: number;
  readonly motionHistory?: readonly number[];
  readonly windowCapacity?: number;
  readonly selectedSegmentId?: string;
  readonly onSelectSegment?: (segment: ContinuousSignSegment) => void;
  readonly onClearPhrase?: () => void;
  readonly className?: string;
}

function clampUnit(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function formatDurationMs(startMs: number, endMs: number): string {
  const delta = Math.max(0, endMs - startMs);
  if (delta < 1000) return `${Math.round(delta)}ms`;
  return `${(delta / 1000).toFixed(2)}s`;
}

function confidenceTone(confidence: number): string {
  if (confidence >= 0.9) {
    return 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200';
  }
  if (confidence >= 0.75) {
    return 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200';
  }
  return 'border-amber-500/40 bg-amber-500/15 text-amber-200';
}

export const ContinuousPhraseTimeline: React.FC<ContinuousPhraseTimelineProps> = ({
  state,
  motionEnergy = 0,
  motionHistory = [],
  windowCapacity = DEFAULT_TEMPORAL_WINDOW_CONFIG.windowSize,
  selectedSegmentId,
  onSelectSegment,
  onClearPhrase,
  className = '',
}) => {
  const safeCapacity = Math.max(1, windowCapacity);
  const bufferPct = Math.round(clampUnit(state.activeWindowFrames / safeCapacity) * 100);
  const clampedEnergy = clampUnit(motionEnergy / 0.15);

  const timelineLayout = useMemo(() => {
    const segments = state.committedSegments;
    if (segments.length === 0) {
      return {
        totalSpanMs: 0,
        bars: [] as Array<{ segment: ContinuousSignSegment; xPct: number; widthPct: number }>,
      };
    }
    const minStart = Math.min(...segments.map((s) => s.startTimestampMs));
    const maxEnd = Math.max(...segments.map((s) => s.endTimestampMs));
    const totalSpanMs = Math.max(1, maxEnd - minStart);

    const bars = segments.map((segment) => {
      const startOffset = Math.max(0, segment.startTimestampMs - minStart);
      const duration = Math.max(20, segment.endTimestampMs - segment.startTimestampMs);
      const xPct = (startOffset / totalSpanMs) * 100;
      const widthPct = Math.min(100 - xPct, Math.max(4, (duration / totalSpanMs) * 100));
      return { segment, xPct, widthPct };
    });

    return { totalSpanMs, bars };
  }, [state.committedSegments]);

  const sparklinePath = useMemo(() => {
    const samples = motionHistory.length > 0 ? motionHistory.slice(-24) : [motionEnergy];
    if (samples.length === 1) {
      const y = 20 - clampUnit(samples[0] / 0.15) * 16;
      return `M 0 ${y.toFixed(1)} L 120 ${y.toFixed(1)}`;
    }
    const maxSample = Math.max(0.05, ...samples);
    return samples
      .map((val, idx) => {
        const x = (idx / (samples.length - 1)) * 120;
        const y = 20 - clampUnit(val / maxSample) * 16;
        return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');
  }, [motionEnergy, motionHistory]);

  const transcript = state.committedSegments.map((s) => s.gloss).join(' ');
  const isIdle =
    state.committedSegments.length === 0 && !state.pendingGloss && state.activeWindowFrames === 0;

  return (
    <section
      role="region"
      aria-label="Continuous Phrase Timeline"
      className={`rounded-xl border border-slate-800 bg-slate-950/85 p-4 text-slate-200 shadow-xl backdrop-blur-md ${className}`}
    >
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                isIdle ? 'bg-slate-500' : state.pendingGloss ? 'bg-amber-400' : 'bg-emerald-400'
              }`}
              aria-hidden="true"
            />
            <h3 className="text-xs font-mono uppercase tracking-wider text-cyan-300">
              Continuous Phrase Stream
            </h3>
            <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[10px] font-mono text-slate-400">
              {state.sessionId}
            </span>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {state.committedSegments.length} committed gloss
            {state.committedSegments.length === 1 ? '' : 'es'} · Window {state.activeWindowFrames}/
            {safeCapacity} frames
          </p>
        </div>

        <div className="flex items-center gap-2">
          {state.pendingGloss ? (
            <span className="rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[11px] font-mono text-amber-200">
              PENDING: {state.pendingGloss}
            </span>
          ) : null}
          {onClearPhrase && state.committedSegments.length > 0 ? (
            <button
              type="button"
              onClick={onClearPhrase}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-300 transition-colors hover:border-slate-600 hover:text-white"
            >
              Clear Phrase
            </button>
          ) : null}
        </div>
      </header>

      <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/60 p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Temporal Ring Buffer</span>
            <span className="font-mono text-slate-200">{bufferPct}%</span>
          </div>
          <div
            role="progressbar"
            aria-label="Temporal window buffer readiness"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={bufferPct}
            className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800"
          >
            <div
              className="h-full rounded-full bg-cyan-400 transition-all"
              style={{ width: `${bufferPct}%` }}
            />
          </div>
        </div>

        <div className="flex items-center justify-between gap-3 rounded-lg border border-slate-800/80 bg-slate-900/60 p-2.5">
          <div>
            <div className="text-[11px] text-slate-400">Motion Energy (RMS)</div>
            <div className="font-mono text-xs text-slate-100">
              {motionEnergy.toFixed(4)} ({Math.round(clampedEnergy * 100)}%)
            </div>
          </div>
          <svg
            width="120"
            height="24"
            viewBox="0 0 120 24"
            aria-label="Motion energy sparkline"
            className="shrink-0"
          >
            <path
              d={sparklinePath}
              fill="none"
              stroke="#22d3ee"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      </div>

      {state.committedSegments.length === 0 ? (
        <p className="mt-4 rounded-lg border border-dashed border-slate-800 py-5 text-center text-xs text-slate-400">
          {isIdle
            ? 'Awaiting continuous sign frames to assemble temporal gloss phrases.'
            : 'Buffering landmark windows; hold sign briefly to commit first gloss segment.'}
        </p>
      ) : (
        <div className="mt-3 space-y-3">
          <div className="rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-2">
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
              Assembled Gloss Transcript
            </div>
            <p className="mt-1 text-sm font-semibold tracking-wide text-white">{transcript}</p>
          </div>

          <div>
            <svg
              viewBox="0 0 400 26"
              className="h-6 w-full"
              role="img"
              aria-label="Proportional sign segment timeline"
            >
              <rect x="0" y="9" width="400" height="8" rx="4" fill="#0f172a" />
              {timelineLayout.bars.map(({ segment, xPct, widthPct }) => {
                const isSelected = selectedSegmentId === segment.segmentId;
                return (
                  <rect
                    key={segment.segmentId}
                    x={(xPct / 100) * 400}
                    y="6"
                    width={Math.max(8, (widthPct / 100) * 400)}
                    height="14"
                    rx="3"
                    fill={isSelected ? '#38bdf8' : '#10b981'}
                    fillOpacity={isSelected ? 0.95 : 0.75}
                  />
                );
              })}
            </svg>
          </div>

          <ul className="flex flex-wrap gap-2" aria-label="Committed sign segments">
            {state.committedSegments.map((segment) => {
              const isSelected = selectedSegmentId === segment.segmentId;
              return (
                <li key={segment.segmentId}>
                  <button
                    type="button"
                    onClick={() => onSelectSegment?.(segment)}
                    aria-pressed={isSelected}
                    className={`flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition-colors ${confidenceTone(
                      segment.confidence
                    )} ${isSelected ? 'ring-2 ring-cyan-400' : 'hover:brightness-110'}`}
                  >
                    <span className="font-semibold">{segment.gloss}</span>
                    <span className="font-mono text-[10px] opacity-85">
                      {Math.round(segment.confidence * 100)}%
                    </span>
                    <span className="font-mono text-[10px] opacity-70">
                      {formatDurationMs(segment.startTimestampMs, segment.endTimestampMs)}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </section>
  );
};
