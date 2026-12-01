import { describe, expect, it } from 'vitest';
import {
  ContinuousPhraseAssembler,
  TemporalFrameRingBuffer,
  computeMeanMotionEnergy,
} from '../lib/temporalPhraseAssembler';
import {
  HAND_LANDMARK_FEATURE_DIM,
  type TemporalLandmarkFrame,
  type TemporalWindowConfig,
} from '../lib/temporalSequenceSchema';

function makeFrame(
  frameIndex: number,
  timestampMs: number,
  fillValue: number
): TemporalLandmarkFrame {
  const vec = new Float32Array(HAND_LANDMARK_FEATURE_DIM);
  vec.fill(fillValue);
  return {
    frameIndex,
    timestampMs,
    handedness: 'Right',
    detectionConfidence: 0.95,
    normalizedVector: vec,
  };
}

describe('temporalPhraseAssembler', () => {
  it('computes zero motion energy for static frames and positive energy for moving frames', () => {
    const staticFrames = [makeFrame(0, 0, 0.2), makeFrame(1, 33, 0.2)];
    expect(computeMeanMotionEnergy(staticFrames)).toBe(0);

    const movingFrames = [makeFrame(0, 0, 0.0), makeFrame(1, 33, 0.5)];
    expect(computeMeanMotionEnergy(movingFrames)).toBeCloseTo(0.5, 5);
  });

  it('packs tensors on stride intervals and resets on frame gap exceeding maxFrameGapMs', () => {
    const config: TemporalWindowConfig = {
      windowSize: 6,
      strideFrames: 2,
      minActiveFrames: 3,
      maxFrameGapMs: 120,
      paddingMode: 'zero_pad_head',
    };
    const buffer = new TemporalFrameRingBuffer(config);

    expect(buffer.push(makeFrame(0, 100, 0.1)).resetTriggered).toBe(false);
    expect(buffer.extractTensor()).toBeNull();

    buffer.push(makeFrame(1, 133, 0.2));
    buffer.push(makeFrame(2, 166, 0.3));
    expect(buffer.isWindowReady()).toBe(true);

    const firstTensor = buffer.extractTensor();
    expect(firstTensor).not.toBeNull();
    expect(firstTensor?.validFrameCount).toBe(3);

    // Next frame has only 1 frame since emit (< strideFrames=2)
    buffer.push(makeFrame(3, 200, 0.4));
    expect(buffer.isWindowReady()).toBe(false);

    // 2nd frame since emit triggers readiness
    buffer.push(makeFrame(4, 233, 0.5));
    expect(buffer.isWindowReady()).toBe(true);
    expect(buffer.extractTensor()?.validFrameCount).toBe(5);

    // Large timestamp gap resets the ring buffer
    const gapPush = buffer.push(makeFrame(5, 600, 0.9));
    expect(gapPush.resetTriggered).toBe(true);
    expect(buffer.length).toBe(1);
    expect(buffer.extractTensor()).toBeNull();
  });

  it('requires stabilityWindows hysteresis and merges adjacent identical gloss segments', () => {
    const assembler = new ContinuousPhraseAssembler('sess-1', {
      minConfidence: 0.65,
      instantCommitConfidence: 0.95,
      stabilityWindows: 2,
      mergeGapMs: 300,
    });

    // Low confidence ignored
    expect(
      assembler.ingestWindowPrediction(
        {
          gloss: 'HELLO',
          confidence: 0.4,
          startFrame: 0,
          endFrame: 15,
          startTimestampMs: 0,
          endTimestampMs: 500,
        },
        15
      )
    ).toBeNull();

    // First occurrence of HELLO waits in pending state
    expect(
      assembler.ingestWindowPrediction(
        {
          gloss: 'hello',
          confidence: 0.8,
          startFrame: 5,
          endFrame: 20,
          startTimestampMs: 150,
          endTimestampMs: 650,
        },
        20
      )
    ).toBeNull();
    expect(assembler.getState(20).pendingGloss).toBe('HELLO');

    // Second consecutive window commits HELLO
    const committed1 = assembler.ingestWindowPrediction(
      {
        gloss: 'HELLO',
        confidence: 0.86,
        startFrame: 10,
        endFrame: 25,
        startTimestampMs: 300,
        endTimestampMs: 800,
      },
      25
    );
    expect(committed1?.gloss).toBe('HELLO');
    expect(assembler.getState(25).committedSegments).toHaveLength(1);

    // Overlapping continuation merges rather than duplicating
    const merged = assembler.ingestWindowPrediction(
      {
        gloss: 'HELLO',
        confidence: 0.9,
        startFrame: 15,
        endFrame: 30,
        startTimestampMs: 450,
        endTimestampMs: 950,
      },
      30
    );
    expect(merged?.endFrame).toBe(30);
    expect(assembler.getState(30).committedSegments).toHaveLength(1);

    // High confidence (>= instantCommitConfidence) commits immediately
    const committed2 = assembler.ingestWindowPrediction(
      {
        gloss: 'WORLD',
        confidence: 0.97,
        startFrame: 35,
        endFrame: 55,
        startTimestampMs: 1100,
        endTimestampMs: 1700,
      },
      20
    );
    expect(committed2?.gloss).toBe('WORLD');
    expect(assembler.formatGlossTranscript()).toBe('HELLO WORLD');
  });
});
