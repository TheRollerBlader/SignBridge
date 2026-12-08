/**
 * Core mathematical interpolation and co-articulation blending engine for
 * reciprocal Speech-to-ASL 3D hand avatar playback.
 *
 * Consumes `SpeechToSignPlaybackPlan` timelines from `aslPlaybackSchema.ts`
 * and produces smooth 63-dimensional landmark poses at arbitrary timestamps.
 */

import {
  findActiveTimelineItem,
  type AvatarPoseKeyframe,
  type PlaybackEasing,
  type SpeechToSignPlaybackPlan,
  type SpeechToSignTimelineItem,
} from './aslPlaybackSchema';
import type { NonManualMarker } from './signGlossTypes';

const LANDMARK_DIMS = 63;

export interface InterpolatedAvatarPose {
  readonly timeMs: number;
  readonly landmarks63: readonly number[];
  readonly nonManual: NonManualMarker;
  readonly activeGloss: string | null;
  readonly itemIndex: number;
  readonly isTransitioning: boolean;
  readonly progress: number;
}

export interface SamplePlanPoseOptions {
  readonly coarticulationBlend?: boolean;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function createZeroPose(): number[] {
  return new Array<number>(LANDMARK_DIMS).fill(0);
}

/**
 * Evaluates a normalized [0, 1] progress value through a deterministic easing curve.
 */
export function applyPlaybackEasing(t: number, easing: PlaybackEasing): number {
  const u = clamp01(t);
  if (easing === 'linear') {
    return u;
  }
  if (easing === 'easeInOut') {
    return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  }
  // Critically-damped spring approximation settled cleanly to 1.0 at u = 1
  if (u === 0 || u === 1) return u;
  const decay = Math.exp(-6.5 * u);
  const oscillation = Math.cos(Math.PI * 2.2 * u);
  const raw = 1 - decay * oscillation;
  const endOffset = Math.exp(-6.5) * Math.cos(Math.PI * 2.2);
  return clamp01(raw / (1 - endOffset));
}

/**
 * Linearly interpolates between two 63-dimensional hand landmark vectors.
 */
export function lerpLandmarks63(
  from: readonly number[],
  to: readonly number[],
  alpha: number
): number[] {
  const t = clamp01(alpha);
  const out = createZeroPose();
  for (let i = 0; i < LANDMARK_DIMS; i++) {
    const a = typeof from[i] === 'number' && Number.isFinite(from[i]) ? from[i] : 0;
    const b = typeof to[i] === 'number' && Number.isFinite(to[i]) ? to[i] : 0;
    out[i] = a + (b - a) * t;
  }
  return out;
}

function resolveKeyframeSegment(
  keyframes: readonly AvatarPoseKeyframe[],
  localTimeMs: number
): {
  readonly from: AvatarPoseKeyframe;
  readonly to: AvatarPoseKeyframe;
  readonly localAlpha: number;
} {
  if (keyframes.length === 1) {
    return { from: keyframes[0], to: keyframes[0], localAlpha: 0 };
  }

  for (let i = 0; i < keyframes.length - 1; i++) {
    const curr = keyframes[i];
    const next = keyframes[i + 1];
    if (localTimeMs <= next.timeOffsetMs) {
      const span = next.timeOffsetMs - curr.timeOffsetMs;
      const alpha = span > 0 ? clamp01((localTimeMs - curr.timeOffsetMs) / span) : 1;
      return { from: curr, to: next, localAlpha: alpha };
    }
  }

  const last = keyframes[keyframes.length - 1];
  return { from: last, to: last, localAlpha: 1 };
}

/**
 * Samples an interpolated 63-dim landmark pose within a single SpeechToSignTimelineItem.
 */
export function sampleItemPoseAtTime(
  item: SpeechToSignTimelineItem,
  timeMs: number
): InterpolatedAvatarPose {
  const span = item.endMs - item.startMs;
  const rawProgress = span > 0 ? clamp01((timeMs - item.startMs) / span) : 1;

  if (item.keyframes.length === 0) {
    return {
      timeMs,
      landmarks63: createZeroPose(),
      nonManual: item.token.nonManual ?? 'neutral',
      activeGloss: item.token.gloss,
      itemIndex: -1,
      isTransitioning: false,
      progress: rawProgress,
    };
  }

  const localTimeMs = Math.max(0, timeMs - item.startMs);
  const { from, to, localAlpha } = resolveKeyframeSegment(item.keyframes, localTimeMs);
  const easedAlpha = applyPlaybackEasing(localAlpha, to.easing);

  return {
    timeMs,
    landmarks63: lerpLandmarks63(from.landmarks63, to.landmarks63, easedAlpha),
    nonManual: easedAlpha < 0.5 ? from.nonManual : to.nonManual,
    activeGloss: item.token.gloss,
    itemIndex: -1,
    isTransitioning: false,
    progress: rawProgress,
  };
}

/**
 * Samples a SpeechToSignPlaybackPlan at any timestamp, blending inter-sign gaps
 * smoothly via co-articulation between adjacent timeline items.
 */
export function samplePlaybackPlanPose(
  plan: SpeechToSignPlaybackPlan,
  timeMs: number,
  options: SamplePlanPoseOptions = {}
): InterpolatedAvatarPose {
  const blendGaps = options.coarticulationBlend ?? true;
  if (plan.items.length === 0 || !Number.isFinite(timeMs)) {
    return {
      timeMs: Number.isFinite(timeMs) ? timeMs : 0,
      landmarks63: createZeroPose(),
      nonManual: 'neutral',
      activeGloss: null,
      itemIndex: -1,
      isTransitioning: false,
      progress: 0,
    };
  }

  const totalProgress =
    plan.totalDurationMs > 0 ? clamp01(timeMs / plan.totalDurationMs) : 0;

  if (timeMs <= plan.items[0].startMs) {
    const first = plan.items[0];
    const firstKf = first.keyframes[0];
    return {
      timeMs,
      landmarks63: firstKf ? [...firstKf.landmarks63] : createZeroPose(),
      nonManual: firstKf?.nonManual ?? first.token.nonManual ?? 'neutral',
      activeGloss: timeMs === first.startMs ? first.token.gloss : null,
      itemIndex: timeMs === first.startMs ? 0 : -1,
      isTransitioning: false,
      progress: totalProgress,
    };
  }

  const lastItem = plan.items[plan.items.length - 1];
  if (timeMs >= lastItem.endMs) {
    const lastKf = lastItem.keyframes[lastItem.keyframes.length - 1];
    return {
      timeMs,
      landmarks63: lastKf ? [...lastKf.landmarks63] : createZeroPose(),
      nonManual: lastKf?.nonManual ?? lastItem.token.nonManual ?? 'neutral',
      activeGloss: timeMs === lastItem.endMs ? lastItem.token.gloss : null,
      itemIndex: timeMs === lastItem.endMs ? plan.items.length - 1 : -1,
      isTransitioning: false,
      progress: 1,
    };
  }

  const active = findActiveTimelineItem(plan, timeMs);
  if (active.item !== null) {
    const pose = sampleItemPoseAtTime(active.item, timeMs);
    return {
      ...pose,
      itemIndex: active.itemIndex,
      progress: totalProgress,
    };
  }

  // Time falls in an inter-sign gap: interpolate co-articulation between prev and next items
  for (let i = 0; i < plan.items.length - 1; i++) {
    const prev = plan.items[i];
    const next = plan.items[i + 1];
    if (timeMs > prev.endMs && timeMs < next.startMs) {
      const gapSpan = next.startMs - prev.endMs;
      const rawAlpha = gapSpan > 0 ? clamp01((timeMs - prev.endMs) / gapSpan) : 0;
      const prevKf = prev.keyframes[prev.keyframes.length - 1];
      const nextKf = next.keyframes[0];

      if (!blendGaps || !prevKf || !nextKf) {
        return {
          timeMs,
          landmarks63: createZeroPose(),
          nonManual: 'neutral',
          activeGloss: null,
          itemIndex: -1,
          isTransitioning: true,
          progress: totalProgress,
        };
      }

      const eased = applyPlaybackEasing(rawAlpha, 'easeInOut');
      return {
        timeMs,
        landmarks63: lerpLandmarks63(prevKf.landmarks63, nextKf.landmarks63, eased),
        nonManual: eased < 0.5 ? prevKf.nonManual : nextKf.nonManual,
        activeGloss: null,
        itemIndex: -1,
        isTransitioning: true,
        progress: totalProgress,
      };
    }
  }

  return {
    timeMs,
    landmarks63: createZeroPose(),
    nonManual: 'neutral',
    activeGloss: null,
    itemIndex: -1,
    isTransitioning: false,
    progress: totalProgress,
  };
}
