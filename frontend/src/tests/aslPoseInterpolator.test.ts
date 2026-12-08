/**
 * Unit tests for Speech-to-ASL avatar pose interpolation and co-articulation blending.
 */

import { describe, it, expect } from 'vitest';
import { buildSpeechToSignPlaybackPlan } from '../lib/aslPlaybackSchema';
import {
  applyPlaybackEasing,
  lerpLandmarks63,
  sampleItemPoseAtTime,
  samplePlaybackPlanPose,
} from '../lib/aslPoseInterpolator';
import type { SignGlossSequence } from '../lib/signGlossTypes';
import type { SignVocabularyEntry } from '../lib/vocabularyStore';

function makeVector63(fill: number): number[] {
  return new Array<number>(63).fill(fill);
}

describe('aslPoseInterpolator core math and co-articulation', () => {
  it('evaluates linear, easeInOut, and spring easing curves within [0, 1] bounds', () => {
    expect(applyPlaybackEasing(-0.5, 'linear')).toBe(0);
    expect(applyPlaybackEasing(0.5, 'linear')).toBeCloseTo(0.5, 6);
    expect(applyPlaybackEasing(1.5, 'linear')).toBe(1);

    expect(applyPlaybackEasing(0, 'easeInOut')).toBe(0);
    expect(applyPlaybackEasing(0.5, 'easeInOut')).toBeCloseTo(0.5, 6);
    expect(applyPlaybackEasing(1, 'easeInOut')).toBe(1);
    expect(applyPlaybackEasing(0.25, 'easeInOut')).toBeLessThan(0.25);

    expect(applyPlaybackEasing(0, 'spring')).toBe(0);
    expect(applyPlaybackEasing(1, 'spring')).toBe(1);
    const midSpring = applyPlaybackEasing(0.4, 'spring');
    expect(midSpring).toBeGreaterThan(0.5);
    expect(midSpring).toBeLessThanOrEqual(1);
  });

  it('interpolates 63-dimensional landmark vectors and clamps alpha', () => {
    const a = makeVector63(0);
    const b = makeVector63(2);

    const mid = lerpLandmarks63(a, b, 0.25);
    expect(mid).toHaveLength(63);
    expect(mid[0]).toBeCloseTo(0.5, 6);
    expect(mid[62]).toBeCloseTo(0.5, 6);

    expect(lerpLandmarks63(a, b, -1)[0]).toBe(0);
    expect(lerpLandmarks63(a, b, 2)[0]).toBe(2);
  });

  it('interpolates intra-sign keyframes and co-articulates across inter-sign gaps', () => {
    const sequence: SignGlossSequence = {
      sequenceId: 'seq_interp',
      englishTranslation: 'Hello thanks',
      confidence: 0.95,
      verified: true,
      tokens: [
        { id: 't1', gloss: 'HELLO', type: 'lexical', durationMs: 400 },
        { id: 't2', gloss: 'THANKS', type: 'lexical', durationMs: 400, nonManual: 'affirmation' },
      ],
    };

    const vocab: SignVocabularyEntry[] = [
      {
        id: 'v_hello',
        term: 'hello',
        gloss: 'HELLO',
        category: 'word',
        keyframeVectors: [makeVector63(0), makeVector63(1)],
        lastSyncedAt: 1700000000000,
      },
      {
        id: 'v_thanks',
        term: 'thanks',
        gloss: 'THANKS',
        category: 'word',
        keyframeVectors: [makeVector63(3), makeVector63(5)],
        lastSyncedAt: 1700000000000,
      },
    ];

    const plan = buildSpeechToSignPlaybackPlan(sequence, vocab, { interSignGapMs: 200 });

    // Inside first item at midpoint (200ms) -> interpolates between 0 and 1
    const insideFirst = sampleItemPoseAtTime(plan.items[0], 200);
    expect(insideFirst.activeGloss).toBe('HELLO');
    expect(insideFirst.landmarks63[0]).toBeCloseTo(1, 3);

    // Midpoint of inter-sign gap (500ms between 400ms and 600ms) -> blends 1.0 -> 3.0 = 2.0
    const gapPose = samplePlaybackPlanPose(plan, 500);
    expect(gapPose.isTransitioning).toBe(true);
    expect(gapPose.activeGloss).toBeNull();
    expect(gapPose.landmarks63[0]).toBeCloseTo(2.0, 5);

    // With coarticulationBlend disabled, gap returns neutral zero pose
    const neutralGap = samplePlaybackPlanPose(plan, 500, { coarticulationBlend: false });
    expect(neutralGap.isTransitioning).toBe(true);
    expect(neutralGap.landmarks63[0]).toBe(0);

    // Past total duration clamps to final keyframe pose
    const endPose = samplePlaybackPlanPose(plan, 5000);
    expect(endPose.progress).toBe(1);
    expect(endPose.landmarks63[0]).toBe(5);
  });
});
