/**
 * TypeScript contracts and timeline scaffolding for reciprocal Hearing-to-Deaf
 * Speech-to-ASL gloss playback and 3D hand avatar keyframe sequencing.
 *
 * Bridges `signGlossTypes.ts` linguistic tokens and `vocabularyStore.ts`
 * cached 63-dim landmark keyframes into deterministic timeline playback plans.
 */

import type { NonManualMarker, SignGlossSequence, SignGlossToken } from './signGlossTypes';
import type { SignVocabularyEntry } from './vocabularyStore';

export type PlaybackEasing = 'linear' | 'easeInOut' | 'spring';

export type PlaybackSourceKind = 'vocabulary' | 'fingerspell_fallback';

export type AvatarPlaybackStatus = 'idle' | 'playing' | 'paused' | 'completed';

/**
 * Single 3D hand-pose target frame within a sign animation clip.
 */
export interface AvatarPoseKeyframe {
  readonly timeOffsetMs: number;
  readonly durationMs: number;
  readonly landmarks63: readonly number[];
  readonly nonManual: NonManualMarker;
  readonly easing: PlaybackEasing;
  readonly glossId?: string;
}

/**
 * Scheduled timeline item binding a linguistic gloss token to an avatar clip window.
 */
export interface SpeechToSignTimelineItem {
  readonly token: SignGlossToken;
  readonly startMs: number;
  readonly endMs: number;
  readonly matchedEntryId?: string;
  readonly source: PlaybackSourceKind;
  readonly keyframes: readonly AvatarPoseKeyframe[];
}

/**
 * Complete playback plan produced for a spoken English utterance and ASL gloss sequence.
 */
export interface SpeechToSignPlaybackPlan {
  readonly planId: string;
  readonly sourceTranscript: string;
  readonly totalDurationMs: number;
  readonly fps: number;
  readonly items: readonly SpeechToSignTimelineItem[];
  readonly missingGlosses: readonly string[];
}

/**
 * Live runtime state for the reciprocal ASL avatar player component.
 */
export interface AvatarPlaybackState {
  readonly status: AvatarPlaybackStatus;
  readonly currentTimeMs: number;
  readonly activeItemIndex: number;
  readonly playbackRate: number;
}

export interface BuildPlaybackPlanOptions {
  readonly planId?: string;
  readonly defaultTokenDurationMs?: number;
  readonly interSignGapMs?: number;
  readonly fps?: number;
}

export interface ActiveTimelineLookup {
  readonly itemIndex: number;
  readonly item: SpeechToSignTimelineItem | null;
  readonly localProgress: number;
}

const EXPECTED_LANDMARK_DIMS = 63;
const DEFAULT_TOKEN_DURATION_MS = 850;
const DEFAULT_INTER_SIGN_GAP_MS = 120;
const DEFAULT_PLAYBACK_FPS = 30;
const VALID_EASINGS: readonly PlaybackEasing[] = ['linear', 'easeInOut', 'spring'];

/**
 * Validates that an unknown object conforms strictly to the AvatarPoseKeyframe contract.
 */
export function isAvatarPoseKeyframe(val: unknown): val is AvatarPoseKeyframe {
  if (!val || typeof val !== 'object') return false;
  const kf = val as Record<string, unknown>;

  if (typeof kf.timeOffsetMs !== 'number' || !Number.isFinite(kf.timeOffsetMs) || kf.timeOffsetMs < 0) {
    return false;
  }
  if (typeof kf.durationMs !== 'number' || !Number.isFinite(kf.durationMs) || kf.durationMs <= 0) {
    return false;
  }
  if (!VALID_EASINGS.includes(kf.easing as PlaybackEasing)) {
    return false;
  }
  if (typeof kf.nonManual !== 'string' || kf.nonManual.trim().length === 0) {
    return false;
  }
  if (!Array.isArray(kf.landmarks63) || kf.landmarks63.length !== EXPECTED_LANDMARK_DIMS) {
    return false;
  }

  return kf.landmarks63.every((v) => typeof v === 'number' && Number.isFinite(v));
}

function normalizeVocabularyMap(
  vocabulary: ReadonlyMap<string, SignVocabularyEntry> | readonly SignVocabularyEntry[]
): Map<string, SignVocabularyEntry> {
  const index = new Map<string, SignVocabularyEntry>();
  const entries = Array.isArray(vocabulary) ? vocabulary : Array.from(vocabulary.values());
  for (const entry of entries) {
    const key = entry.gloss.trim().toUpperCase();
    if (key.length > 0 && !index.has(key)) {
      index.set(key, entry);
    }
  }
  return index;
}

function buildKeyframesForToken(
  token: SignGlossToken,
  entry: SignVocabularyEntry | undefined,
  clipDurationMs: number
): AvatarPoseKeyframe[] {
  const nonManual: NonManualMarker = token.nonManual ?? 'neutral';
  const rawVectors = entry?.keyframeVectors?.filter(
    (vec) => Array.isArray(vec) && vec.length === EXPECTED_LANDMARK_DIMS && vec.every(Number.isFinite)
  );

  if (!rawVectors || rawVectors.length === 0) {
    const neutralRest = new Array<number>(EXPECTED_LANDMARK_DIMS).fill(0);
    return [
      {
        timeOffsetMs: 0,
        durationMs: clipDurationMs,
        landmarks63: neutralRest,
        nonManual,
        easing: 'easeInOut',
        glossId: token.id,
      },
    ];
  }

  const perFrameMs = clipDurationMs / rawVectors.length;
  return rawVectors.map((vec, idx) => ({
    timeOffsetMs: Math.round(idx * perFrameMs),
    durationMs: Math.max(1, Math.round(perFrameMs)),
    landmarks63: [...vec],
    nonManual,
    easing: idx === 0 ? 'easeInOut' : 'spring',
    glossId: token.id,
  }));
}

/**
 * Compiles a SignGlossSequence against cached vocabulary entries into a deterministic
 * SpeechToSignPlaybackPlan with non-overlapping timeline windows and missing-gloss diagnostics.
 */
export function buildSpeechToSignPlaybackPlan(
  sequence: SignGlossSequence,
  vocabulary: ReadonlyMap<string, SignVocabularyEntry> | readonly SignVocabularyEntry[],
  options: BuildPlaybackPlanOptions = {}
): SpeechToSignPlaybackPlan {
  const defaultDuration =
    options.defaultTokenDurationMs && options.defaultTokenDurationMs > 0
      ? options.defaultTokenDurationMs
      : DEFAULT_TOKEN_DURATION_MS;
  const gapMs =
    options.interSignGapMs !== undefined && options.interSignGapMs >= 0
      ? options.interSignGapMs
      : DEFAULT_INTER_SIGN_GAP_MS;
  const fps = options.fps && options.fps > 0 ? options.fps : DEFAULT_PLAYBACK_FPS;

  const vocabIndex = normalizeVocabularyMap(vocabulary);
  const items: SpeechToSignTimelineItem[] = [];
  const missingGlossSet = new Set<string>();

  let cursorMs = 0;

  for (let i = 0; i < sequence.tokens.length; i++) {
    const token = sequence.tokens[i];
    const normalizedGloss = token.gloss.trim().toUpperCase();
    const matchedEntry = vocabIndex.get(normalizedGloss);
    const repetitions = token.repetitions && token.repetitions >= 1 ? token.repetitions : 1;
    const baseDuration = token.durationMs && token.durationMs > 0 ? token.durationMs : defaultDuration;
    const clipDurationMs = Math.round(baseDuration * repetitions);

    const hasCachedKeyframes = Boolean(
      matchedEntry?.keyframeVectors && matchedEntry.keyframeVectors.length > 0
    );
    const source: PlaybackSourceKind = hasCachedKeyframes ? 'vocabulary' : 'fingerspell_fallback';

    if (!hasCachedKeyframes) {
      missingGlossSet.add(normalizedGloss);
    }

    const keyframes = buildKeyframesForToken(token, matchedEntry, clipDurationMs);
    const startMs = cursorMs;
    const endMs = startMs + clipDurationMs;

    items.push({
      token,
      startMs,
      endMs,
      matchedEntryId: matchedEntry?.id,
      source,
      keyframes,
    });

    cursorMs = endMs + (i < sequence.tokens.length - 1 ? gapMs : 0);
  }

  return {
    planId: options.planId ?? `plan_${sequence.sequenceId}`,
    sourceTranscript: sequence.englishTranslation ?? '',
    totalDurationMs: items.length > 0 ? items[items.length - 1].endMs : 0,
    fps,
    items,
    missingGlosses: Array.from(missingGlossSet),
  };
}

/**
 * Resolves the active SpeechToSignTimelineItem and normalized [0, 1] progress
 * for a given playback timestamp.
 */
export function findActiveTimelineItem(
  plan: SpeechToSignPlaybackPlan,
  timeMs: number
): ActiveTimelineLookup {
  if (!Number.isFinite(timeMs) || timeMs < 0 || plan.items.length === 0) {
    return { itemIndex: -1, item: null, localProgress: 0 };
  }

  for (let i = 0; i < plan.items.length; i++) {
    const item = plan.items[i];
    if (timeMs >= item.startMs && timeMs <= item.endMs) {
      const span = item.endMs - item.startMs;
      const localProgress = span > 0 ? Math.min(1, Math.max(0, (timeMs - item.startMs) / span)) : 1;
      return { itemIndex: i, item, localProgress };
    }
  }

  return { itemIndex: -1, item: null, localProgress: 0 };
}
