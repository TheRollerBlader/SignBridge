import { parseGlossString } from './signGlossTypes';
import {
  DEFAULT_TEMPORAL_WINDOW_CONFIG,
  HAND_LANDMARK_FEATURE_DIM,
  packTemporalWindowTensor,
  type ContinuousSignSegment,
  type PhraseAssemblyState,
  type TemporalLandmarkFrame,
  type TemporalWindowConfig,
  type TemporalWindowTensor,
} from './temporalSequenceSchema';

export interface PhraseAssemblerConfig {
  readonly minConfidence: number;
  readonly instantCommitConfidence: number;
  readonly stabilityWindows: number;
  readonly mergeGapMs: number;
  readonly blankLabels: readonly string[];
}

export const DEFAULT_PHRASE_ASSEMBLER_CONFIG: PhraseAssemblerConfig = {
  minConfidence: 0.65,
  instantCommitConfidence: 0.92,
  stabilityWindows: 2,
  mergeGapMs: 450,
  blankLabels: ['', 'BLANK', 'IDLE', '<BLANK>', 'NONE'],
};

export interface WindowPredictionInput {
  readonly gloss: string;
  readonly confidence: number;
  readonly startFrame: number;
  readonly endFrame: number;
  readonly startTimestampMs: number;
  readonly endTimestampMs: number;
}

/**
 * Computes root-mean-square frame-to-frame motion energy across a buffer of
 * normalized 63-float landmark vectors. Useful for resting-hand / transition gating.
 */
export function computeMeanMotionEnergy(
  frames: readonly TemporalLandmarkFrame[]
): number {
  if (frames.length < 2) return 0;

  let totalSquaredDelta = 0;
  let pairCount = 0;

  for (let i = 1; i < frames.length; i++) {
    const prev = frames[i - 1].normalizedVector;
    const curr = frames[i].normalizedVector;
    if (
      prev.length !== HAND_LANDMARK_FEATURE_DIM ||
      curr.length !== HAND_LANDMARK_FEATURE_DIM
    ) {
      throw new Error(
        `Landmark vector must have length ${HAND_LANDMARK_FEATURE_DIM}`
      );
    }

    let frameDistSq = 0;
    for (let j = 0; j < HAND_LANDMARK_FEATURE_DIM; j++) {
      const diff = curr[j] - prev[j];
      frameDistSq += diff * diff;
    }
    totalSquaredDelta += frameDistSq / HAND_LANDMARK_FEATURE_DIM;
    pairCount++;
  }

  return pairCount > 0 ? Math.sqrt(totalSquaredDelta / pairCount) : 0;
}

/**
 * Chronological sliding-window ring buffer that enforces temporal continuity,
 * automatically resets on tracking gaps exceeding maxFrameGapMs, and packs
 * [1, T, 63] ONNX tensors on configured stride intervals.
 */
export class TemporalFrameRingBuffer {
  private readonly config: TemporalWindowConfig;
  private frames: TemporalLandmarkFrame[] = [];
  private framesSinceEmit = 0;
  private hasEmitted = false;

  constructor(config: TemporalWindowConfig = DEFAULT_TEMPORAL_WINDOW_CONFIG) {
    this.config = config;
  }

  public get length(): number {
    return this.frames.length;
  }

  public clear(): void {
    this.frames = [];
    this.framesSinceEmit = 0;
    this.hasEmitted = false;
  }

  public push(frame: TemporalLandmarkFrame): { resetTriggered: boolean } {
    if (frame.normalizedVector.length !== HAND_LANDMARK_FEATURE_DIM) {
      throw new Error(
        `Expected ${HAND_LANDMARK_FEATURE_DIM} features, received ${frame.normalizedVector.length}`
      );
    }

    let resetTriggered = false;
    if (this.frames.length > 0) {
      const prev = this.frames[this.frames.length - 1];
      if (frame.timestampMs < prev.timestampMs) {
        throw new Error(
          `Out-of-order frame timestamp ${frame.timestampMs} < ${prev.timestampMs}`
        );
      }
      if (frame.timestampMs - prev.timestampMs > this.config.maxFrameGapMs) {
        this.clear();
        resetTriggered = true;
      }
    }

    this.frames.push(frame);
    if (this.frames.length > this.config.windowSize) {
      this.frames.shift();
    }
    this.framesSinceEmit++;

    return { resetTriggered };
  }

  public isWindowReady(): boolean {
    if (this.frames.length < this.config.minActiveFrames) {
      return false;
    }
    if (
      this.config.paddingMode === 'reject_short' &&
      this.frames.length < this.config.windowSize
    ) {
      return false;
    }
    if (!this.hasEmitted) {
      return true;
    }
    return this.framesSinceEmit >= this.config.strideFrames;
  }

  public extractTensor(): TemporalWindowTensor | null {
    if (!this.isWindowReady()) {
      return null;
    }
    const tensor = packTemporalWindowTensor(this.frames, this.config);
    this.framesSinceEmit = 0;
    this.hasEmitted = true;
    return tensor;
  }

  public getMotionEnergy(): number {
    return computeMeanMotionEnergy(this.frames);
  }
}

/**
 * Stateful CTC-style temporal phrase assembler that converts overlapping
 * window predictions into deduplicated ContinuousSignSegment sequences.
 */
export class ContinuousPhraseAssembler {
  private readonly sessionId: string;
  private readonly config: PhraseAssemblerConfig;
  private readonly segments: ContinuousSignSegment[] = [];
  private pendingGloss: string | null = null;
  private pendingStreak = 0;
  private lastActiveWindowFrames = 0;
  private updatedAtMs = 0;
  private nextSegmentOrdinal = 1;

  constructor(
    sessionId: string,
    config: Partial<PhraseAssemblerConfig> = {}
  ) {
    if (!sessionId.trim()) {
      throw new Error('sessionId must be non-empty');
    }
    this.sessionId = sessionId;
    this.config = { ...DEFAULT_PHRASE_ASSEMBLER_CONFIG, ...config };
  }

  public ingestWindowPrediction(
    prediction: WindowPredictionInput,
    activeWindowFrames: number
  ): ContinuousSignSegment | null {
    const normalizedGloss = prediction.gloss.trim().toUpperCase();
    this.lastActiveWindowFrames = activeWindowFrames;
    this.updatedAtMs = Math.max(this.updatedAtMs, prediction.endTimestampMs);

    const isBlank = this.config.blankLabels.includes(normalizedGloss);
    if (
      isBlank ||
      !Number.isFinite(prediction.confidence) ||
      prediction.confidence < this.config.minConfidence
    ) {
      this.pendingGloss = null;
      this.pendingStreak = 0;
      return null;
    }

    if (this.pendingGloss === normalizedGloss) {
      this.pendingStreak++;
    } else {
      this.pendingGloss = normalizedGloss;
      this.pendingStreak = 1;
    }

    const shouldCommit =
      this.pendingStreak >= this.config.stabilityWindows ||
      prediction.confidence >= this.config.instantCommitConfidence;

    if (!shouldCommit) {
      return null;
    }

    const last = this.segments[this.segments.length - 1];
    if (
      last &&
      last.gloss === normalizedGloss &&
      prediction.startTimestampMs - last.endTimestampMs <= this.config.mergeGapMs
    ) {
      const merged: ContinuousSignSegment = {
        ...last,
        endFrame: Math.max(last.endFrame, prediction.endFrame),
        endTimestampMs: Math.max(last.endTimestampMs, prediction.endTimestampMs),
        confidence: Number(
          ((last.confidence + prediction.confidence) / 2).toFixed(4)
        ),
      };
      this.segments[this.segments.length - 1] = merged;
      return merged;
    }

    const parsedTokens = parseGlossString(normalizedGloss);
    const segment: ContinuousSignSegment = {
      segmentId: `${this.sessionId}-seg-${this.nextSegmentOrdinal++}`,
      gloss: normalizedGloss,
      startFrame: prediction.startFrame,
      endFrame: prediction.endFrame,
      startTimestampMs: prediction.startTimestampMs,
      endTimestampMs: prediction.endTimestampMs,
      confidence: Number(prediction.confidence.toFixed(4)),
      token: parsedTokens[0],
    };

    this.segments.push(segment);
    return segment;
  }

  public getState(activeWindowFrames: number = this.lastActiveWindowFrames): PhraseAssemblyState {
    return {
      sessionId: this.sessionId,
      activeWindowFrames,
      committedSegments: [...this.segments],
      pendingGloss: this.pendingGloss,
      updatedAtMs: this.updatedAtMs,
    };
  }

  public formatGlossTranscript(): string {
    return this.segments.map((seg) => seg.gloss).join(' ');
  }

  public reset(): void {
    this.segments.length = 0;
    this.pendingGloss = null;
    this.pendingStreak = 0;
    this.lastActiveWindowFrames = 0;
    this.updatedAtMs = 0;
    this.nextSegmentOrdinal = 1;
  }
}
