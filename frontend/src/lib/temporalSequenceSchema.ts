import type { SignGlossToken } from './signGlossTypes';

/**
 * Architecture & Scaffolding contracts for continuous temporal ASL gesture
 * sequence buffering, [1, T, 63] ONNX tensor assembly, and phrase segmentation.
 */

export const HAND_LANDMARK_FEATURE_DIM = 63; // 21 landmarks * (x, y, z)

export type TemporalPaddingMode = 'zero_pad_head' | 'repeat_first' | 'reject_short';

export interface TemporalWindowConfig {
  readonly windowSize: number;
  readonly strideFrames: number;
  readonly minActiveFrames: number;
  readonly maxFrameGapMs: number;
  readonly paddingMode: TemporalPaddingMode;
}

export interface TemporalLandmarkFrame {
  readonly frameIndex: number;
  readonly timestampMs: number;
  readonly handedness: 'Left' | 'Right' | 'Unknown';
  readonly detectionConfidence: number;
  readonly normalizedVector: Float32Array; // Length 63
}

export interface TemporalWindowTensor {
  readonly shape: readonly [1, number, 63];
  readonly data: Float32Array;
  readonly validFrameCount: number;
  readonly startTimestampMs: number;
  readonly endTimestampMs: number;
}

export interface ContinuousSignSegment {
  readonly segmentId: string;
  readonly gloss: string;
  readonly startFrame: number;
  readonly endFrame: number;
  readonly startTimestampMs: number;
  readonly endTimestampMs: number;
  readonly confidence: number;
  readonly token?: SignGlossToken;
}

export interface PhraseAssemblyState {
  readonly sessionId: string;
  readonly activeWindowFrames: number;
  readonly committedSegments: readonly ContinuousSignSegment[];
  readonly pendingGloss: string | null;
  readonly updatedAtMs: number;
}

export const DEFAULT_TEMPORAL_WINDOW_CONFIG: TemporalWindowConfig = {
  windowSize: 30,
  strideFrames: 5,
  minActiveFrames: 8,
  maxFrameGapMs: 350,
  paddingMode: 'zero_pad_head',
};

/**
 * Runtime type guard for TemporalWindowConfig.
 */
export function isTemporalWindowConfig(value: unknown): value is TemporalWindowConfig {
  if (!value || typeof value !== 'object') return false;
  const c = value as Record<string, unknown>;
  const validModes: readonly TemporalPaddingMode[] = [
    'zero_pad_head',
    'repeat_first',
    'reject_short',
  ];

  return (
    typeof c.windowSize === 'number' &&
    Number.isInteger(c.windowSize) &&
    c.windowSize >= 2 &&
    c.windowSize <= 240 &&
    typeof c.strideFrames === 'number' &&
    Number.isInteger(c.strideFrames) &&
    c.strideFrames >= 1 &&
    c.strideFrames <= c.windowSize &&
    typeof c.minActiveFrames === 'number' &&
    Number.isInteger(c.minActiveFrames) &&
    c.minActiveFrames >= 1 &&
    c.minActiveFrames <= c.windowSize &&
    typeof c.maxFrameGapMs === 'number' &&
    Number.isFinite(c.maxFrameGapMs) &&
    c.maxFrameGapMs > 0 &&
    validModes.includes(c.paddingMode as TemporalPaddingMode)
  );
}

/**
 * Runtime type guard for ContinuousSignSegment.
 */
export function isContinuousSignSegment(value: unknown): value is ContinuousSignSegment {
  if (!value || typeof value !== 'object') return false;
  const s = value as Record<string, unknown>;

  return (
    typeof s.segmentId === 'string' &&
    s.segmentId.trim().length > 0 &&
    typeof s.gloss === 'string' &&
    s.gloss.trim().length > 0 &&
    typeof s.startFrame === 'number' &&
    Number.isInteger(s.startFrame) &&
    s.startFrame >= 0 &&
    typeof s.endFrame === 'number' &&
    Number.isInteger(s.endFrame) &&
    s.endFrame >= s.startFrame &&
    typeof s.startTimestampMs === 'number' &&
    Number.isFinite(s.startTimestampMs) &&
    typeof s.endTimestampMs === 'number' &&
    Number.isFinite(s.endTimestampMs) &&
    s.endTimestampMs >= s.startTimestampMs &&
    typeof s.confidence === 'number' &&
    Number.isFinite(s.confidence) &&
    s.confidence >= 0 &&
    s.confidence <= 1
  );
}

/**
 * Packs a chronological buffer of normalized 63-float landmark frames into a
 * contiguous [1, windowSize, 63] Float32Array ready for ONNX Runtime Web.
 */
export function packTemporalWindowTensor(
  frames: readonly TemporalLandmarkFrame[],
  config: TemporalWindowConfig = DEFAULT_TEMPORAL_WINDOW_CONFIG
): TemporalWindowTensor {
  if (!isTemporalWindowConfig(config)) {
    throw new Error('Invalid TemporalWindowConfig');
  }
  if (frames.length < config.minActiveFrames) {
    throw new Error(
      `Insufficient active frames (${frames.length}) for minActiveFrames=${config.minActiveFrames}`
    );
  }
  if (config.paddingMode === 'reject_short' && frames.length < config.windowSize) {
    throw new Error(
      `Frame buffer (${frames.length}) shorter than windowSize=${config.windowSize} with reject_short policy`
    );
  }

  const slice = frames.slice(-config.windowSize);
  for (let i = 0; i < slice.length; i++) {
    const f = slice[i];
    if (f.normalizedVector.length !== HAND_LANDMARK_FEATURE_DIM) {
      throw new Error(
        `Frame ${f.frameIndex} normalizedVector length ${f.normalizedVector.length} !== ${HAND_LANDMARK_FEATURE_DIM}`
      );
    }
    if (i > 0 && f.timestampMs < slice[i - 1].timestampMs) {
      throw new Error('Temporal landmark frames must be sorted chronologically');
    }
  }

  const data = new Float32Array(config.windowSize * HAND_LANDMARK_FEATURE_DIM);
  const padFrames = config.windowSize - slice.length;

  if (padFrames > 0 && config.paddingMode === 'repeat_first') {
    const firstVec = slice[0].normalizedVector;
    for (let p = 0; p < padFrames; p++) {
      data.set(firstVec, p * HAND_LANDMARK_FEATURE_DIM);
    }
  }

  for (let i = 0; i < slice.length; i++) {
    data.set(slice[i].normalizedVector, (padFrames + i) * HAND_LANDMARK_FEATURE_DIM);
  }

  return {
    shape: [1, config.windowSize, HAND_LANDMARK_FEATURE_DIM],
    data,
    validFrameCount: slice.length,
    startTimestampMs: slice[0].timestampMs,
    endTimestampMs: slice[slice.length - 1].timestampMs,
  };
}
