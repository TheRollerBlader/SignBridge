/**
 * Unit tests for reciprocal Speech-to-ASL playback contracts and timeline scaffolding.
 */

import { describe, it, expect } from 'vitest';
import {
  isAvatarPoseKeyframe,
  buildSpeechToSignPlaybackPlan,
  findActiveTimelineItem,
} from '../lib/aslPlaybackSchema';
import type { SignGlossSequence } from '../lib/signGlossTypes';
import type { SignVocabularyEntry } from '../lib/vocabularyStore';

function makeVector63(fill: number): number[] {
  return new Array<number>(63).fill(fill);
}

describe('aslPlaybackSchema contracts and timeline builder', () => {
  it('validates AvatarPoseKeyframe dimensions and finite coordinates', () => {
    expect(
      isAvatarPoseKeyframe({
        timeOffsetMs: 0,
        durationMs: 400,
        landmarks63: makeVector63(0.25),
        nonManual: 'wh_q',
        easing: 'easeInOut',
      })
    ).toBe(true);

    expect(
      isAvatarPoseKeyframe({
        timeOffsetMs: -1,
        durationMs: 400,
        landmarks63: makeVector63(0.1),
        nonManual: 'neutral',
        easing: 'linear',
      })
    ).toBe(false);

    expect(
      isAvatarPoseKeyframe({
        timeOffsetMs: 0,
        durationMs: 400,
        landmarks63: [0.1, 0.2],
        nonManual: 'neutral',
        easing: 'linear',
      })
    ).toBe(false);

    expect(
      isAvatarPoseKeyframe({
        timeOffsetMs: 0,
        durationMs: 400,
        landmarks63: [Number.NaN, ...new Array<number>(62).fill(0)],
        nonManual: 'neutral',
        easing: 'spring',
      })
    ).toBe(false);
  });

  it('builds deterministic playback plan from vocabulary cache and flags missing glosses', () => {
    const sequence: SignGlossSequence = {
      sequenceId: 'seq_42',
      englishTranslation: 'Hello, where is the lab?',
      confidence: 0.92,
      verified: true,
      tokens: [
        { id: 't1', gloss: 'HELLO', type: 'lexical', durationMs: 600 },
        { id: 't2', gloss: 'LAB', type: 'lexical', repetitions: 2, durationMs: 400, nonManual: 'wh_q' },
      ],
    };

    const vocab: SignVocabularyEntry[] = [
      {
        id: 'v_hello',
        term: 'hello',
        gloss: 'HELLO',
        category: 'word',
        keyframeVectors: [makeVector63(0.1), makeVector63(0.5)],
        lastSyncedAt: 1700000000000,
      },
    ];

    const plan = buildSpeechToSignPlaybackPlan(sequence, vocab, {
      interSignGapMs: 100,
      fps: 60,
    });

    expect(plan.planId).toBe('plan_seq_42');
    expect(plan.fps).toBe(60);
    expect(plan.items).toHaveLength(2);

    expect(plan.items[0].source).toBe('vocabulary');
    expect(plan.items[0].matchedEntryId).toBe('v_hello');
    expect(plan.items[0].startMs).toBe(0);
    expect(plan.items[0].endMs).toBe(600);
    expect(plan.items[0].keyframes).toHaveLength(2);

    expect(plan.items[1].source).toBe('fingerspell_fallback');
    expect(plan.items[1].startMs).toBe(700);
    expect(plan.items[1].endMs).toBe(1500);
    expect(plan.items[1].keyframes[0].nonManual).toBe('wh_q');

    expect(plan.totalDurationMs).toBe(1500);
    expect(plan.missingGlosses).toEqual(['LAB']);
  });

  it('resolves active timeline items and inter-sign gaps accurately', () => {
    const sequence: SignGlossSequence = {
      sequenceId: 'seq_lookup',
      confidence: 1.0,
      verified: true,
      tokens: [
        { id: 't1', gloss: 'YES', type: 'lexical', durationMs: 500 },
        { id: 't2', gloss: 'THANKS', type: 'lexical', durationMs: 500 },
      ],
    };

    const plan = buildSpeechToSignPlaybackPlan(sequence, [], { interSignGapMs: 100 });

    const midFirst = findActiveTimelineItem(plan, 250);
    expect(midFirst.itemIndex).toBe(0);
    expect(midFirst.item?.token.gloss).toBe('YES');
    expect(midFirst.localProgress).toBeCloseTo(0.5, 5);

    const inGap = findActiveTimelineItem(plan, 550);
    expect(inGap.itemIndex).toBe(-1);
    expect(inGap.item).toBeNull();

    const midSecond = findActiveTimelineItem(plan, 850);
    expect(midSecond.itemIndex).toBe(1);
    expect(midSecond.localProgress).toBeCloseTo(0.5, 5);

    const pastEnd = findActiveTimelineItem(plan, 5000);
    expect(pastEnd.itemIndex).toBe(-1);
  });
});
