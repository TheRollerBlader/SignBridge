import { describe, it, expect } from 'vitest';
import {
  DEFAULT_TEMPORAL_WINDOW_CONFIG,
  HAND_LANDMARK_FEATURE_DIM,
  isContinuousSignSegment,
  isTemporalWindowConfig,
  packTemporalWindowTensor,
  type TemporalLandmarkFrame,
} from '../lib/temporalSequenceSchema';

function makeFrame(frameIndex: number, timestampMs: number, fillValue = 0.25): TemporalLandmarkFrame {
  const vec = new Float32Array(HAND_LANDMARK_FEATURE_DIM);
  vec.fill(fillValue);
  return {
    frameIndex,
    timestampMs,
    handedness: 'Right',
    detectionConfidence: 0.94,
    normalizedVector: vec,
  };
}

describe('temporalSequenceSchema', () => {
  it('validates TemporalWindowConfig constraints', () => {
    expect(isTemporalWindowConfig(DEFAULT_TEMPORAL_WINDOW_CONFIG)).toBe(true);
    expect(
      isTemporalWindowConfig({
        ...DEFAULT_TEMPORAL_WINDOW_CONFIG,
        strideFrames: 999,
      })
    ).toBe(false);
    expect(
      isTemporalWindowConfig({
        ...DEFAULT_TEMPORAL_WINDOW_CONFIG,
        paddingMode: 'invalid_mode',
      })
    ).toBe(false);
  });

  it('validates ContinuousSignSegment bounds', () => {
    expect(
      isContinuousSignSegment({
        segmentId: 'seg-001',
        gloss: 'HELLO',
        startFrame: 10,
        endFrame: 28,
        startTimestampMs: 1000,
        endTimestampMs: 1600,
        confidence: 0.91,
      })
    ).toBe(true);

    expect(
      isContinuousSignSegment({
        segmentId: 'seg-002',
        gloss: 'BAD',
        startFrame: 20,
        endFrame: 10,
        startTimestampMs: 1000,
        endTimestampMs: 1200,
        confidence: 0.8,
      })
    ).toBe(false);
  });

  it('packs sliding frames with zero_pad_head and repeat_first policies', () => {
    const frames = Array.from({ length: 10 }, (_, idx) => makeFrame(idx, 100 + idx * 33, idx + 1));

    const zeroPadded = packTemporalWindowTensor(frames, {
      ...DEFAULT_TEMPORAL_WINDOW_CONFIG,
      windowSize: 15,
      minActiveFrames: 8,
      paddingMode: 'zero_pad_head',
    });

    expect(zeroPadded.shape).toEqual([1, 15, 63]);
    expect(zeroPadded.validFrameCount).toBe(10);
    expect(zeroPadded.data[0]).toBe(0);
    expect(zeroPadded.data[5 * 63]).toBe(1);

    const repeatPadded = packTemporalWindowTensor(frames, {
      ...DEFAULT_TEMPORAL_WINDOW_CONFIG,
      windowSize: 15,
      minActiveFrames: 8,
      paddingMode: 'repeat_first',
    });
    expect(repeatPadded.data[0]).toBe(1);
    expect(repeatPadded.data[4 * 63]).toBe(1);
    expect(repeatPadded.data[14 * 63]).toBe(10);
  });

  it('rejects non-chronological frames and insufficient active frames', () => {
    const shortFrames = [makeFrame(0, 100), makeFrame(1, 133)];
    expect(() => packTemporalWindowTensor(shortFrames)).toThrow(/Insufficient active frames/);

    const unordered = Array.from({ length: 8 }, (_, i) =>
      makeFrame(i, i === 5 ? 50 : 100 + i * 33)
    );
    expect(() => packTemporalWindowTensor(unordered)).toThrow(/sorted chronologically/);
  });
});
