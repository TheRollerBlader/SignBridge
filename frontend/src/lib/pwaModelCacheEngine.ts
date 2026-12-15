/**
 * Offline PWA ONNX Model Cache Verification, Diffing, and Eviction Engine.
 *
 * Implements cryptographic SHA-256 artifact verification, incremental manifest
 * delta planning, LRU+priority cache quota eviction, and edge warmup latency
 * estimation for zero-backend SignBridge browser inference.
 */

import type {
  CachedModelArtifactDescriptor,
  EdgeExecutionBackend,
  OfflineBundleManifest,
} from './pwaModelCacheSchema';

export interface CachedArtifactRecord {
  readonly modelId: string;
  readonly version: string;
  readonly sha256Checksum: string;
  readonly byteSize: number;
  readonly lastUsedAtMs: number;
}

export interface ChecksumVerificationResult {
  readonly modelId: string;
  readonly valid: boolean;
  readonly expectedByteSize: number;
  readonly actualByteSize: number;
  readonly expectedSha256: string;
  readonly actualSha256: string;
  readonly reason?: string;
}

export interface ManifestDiffPlan {
  readonly toDownload: readonly CachedModelArtifactDescriptor[];
  readonly unchangedModelIds: readonly string[];
  readonly toPurgeModelIds: readonly string[];
  readonly downloadBytes: number;
  readonly reclaimableBytes: number;
}

export interface CacheEvictionPlan {
  readonly evictModelIds: readonly string[];
  readonly retainedModelIds: readonly string[];
  readonly bytesBefore: number;
  readonly bytesAfter: number;
  readonly reclaimedBytes: number;
  readonly withinBudget: boolean;
}

const BACKEND_INIT_OVERHEAD_MS: Record<EdgeExecutionBackend, number> = {
  webgpu: 180,
  webgl: 260,
  wasm: 120,
};

/**
 * Computes lowercase hexadecimal SHA-256 digest of a binary model buffer.
 * Supports browser Web Crypto as well as Node/jsdom test runtimes.
 */
export async function computeSha256Hex(buffer: ArrayBuffer | Uint8Array): Promise<string> {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) {
    throw new Error('Web Crypto SubtleCrypto API is unavailable in this runtime.');
  }

  const normalized = new Uint8Array(bytes.byteLength);
  normalized.set(bytes);
  const digest = await subtle.digest('SHA-256', normalized.buffer);
  const out = new Uint8Array(digest);
  let hex = '';
  for (let i = 0; i < out.length; i += 1) {
    hex += out[i].toString(16).padStart(2, '0');
  }
  return hex;
}

/**
 * Verifies both byte size and SHA-256 checksum of a cached ONNX artifact payload.
 */
export async function verifyCachedModelChecksum(
  descriptor: CachedModelArtifactDescriptor,
  bytes: ArrayBuffer | Uint8Array
): Promise<ChecksumVerificationResult> {
  const actualByteSize = bytes instanceof Uint8Array ? bytes.byteLength : bytes.byteLength;
  const expectedSha256 = descriptor.sha256Checksum.trim().toLowerCase();

  if (actualByteSize !== descriptor.byteSize) {
    return {
      modelId: descriptor.modelId,
      valid: false,
      expectedByteSize: descriptor.byteSize,
      actualByteSize,
      expectedSha256,
      actualSha256: '',
      reason: `Byte size mismatch: expected ${descriptor.byteSize}, got ${actualByteSize}`,
    };
  }

  const actualSha256 = await computeSha256Hex(bytes);
  const valid = actualSha256 === expectedSha256;

  return {
    modelId: descriptor.modelId,
    valid,
    expectedByteSize: descriptor.byteSize,
    actualByteSize,
    expectedSha256,
    actualSha256,
    reason: valid ? undefined : 'SHA-256 digest mismatch against manifest descriptor',
  };
}

/**
 * Computes incremental download and purge plan between cached artifacts and a target manifest.
 */
export function diffOfflineBundleManifest(
  cachedRecords: readonly CachedArtifactRecord[],
  targetManifest: OfflineBundleManifest
): ManifestDiffPlan {
  const cachedById = new Map<string, CachedArtifactRecord>();
  for (const rec of cachedRecords) {
    cachedById.set(rec.modelId, rec);
  }

  const targetIds = new Set<string>();
  const toDownload: CachedModelArtifactDescriptor[] = [];
  const unchangedModelIds: string[] = [];

  for (const model of targetManifest.models) {
    targetIds.add(model.modelId);
    const existing = cachedById.get(model.modelId);
    const checksumMatches =
      existing !== undefined &&
      existing.version === model.version &&
      existing.byteSize === model.byteSize &&
      existing.sha256Checksum.trim().toLowerCase() === model.sha256Checksum.trim().toLowerCase();

    if (checksumMatches) {
      unchangedModelIds.push(model.modelId);
    } else {
      toDownload.push(model);
    }
  }

  const toPurgeModelIds: string[] = [];
  let reclaimableBytes = 0;
  for (const rec of cachedRecords) {
    if (!targetIds.has(rec.modelId)) {
      toPurgeModelIds.push(rec.modelId);
      reclaimableBytes += rec.byteSize;
    }
  }

  const downloadBytes = toDownload.reduce((sum, item) => sum + item.byteSize, 0);

  return {
    toDownload,
    unchangedModelIds,
    toPurgeModelIds,
    downloadBytes,
    reclaimableBytes,
  };
}

/**
 * Plans LRU cache eviction while protecting models pinned by the active manifest first.
 */
export function planOfflineCacheEviction(
  cachedRecords: readonly CachedArtifactRecord[],
  targetManifest: OfflineBundleManifest,
  maxQuotaBytes: number
): CacheEvictionPlan {
  if (!Number.isFinite(maxQuotaBytes) || maxQuotaBytes < 0) {
    throw new Error('maxQuotaBytes must be a finite non-negative number.');
  }

  const activeIds = new Set(targetManifest.models.map((m) => m.modelId));
  const bytesBefore = cachedRecords.reduce((sum, rec) => sum + rec.byteSize, 0);

  if (bytesBefore <= maxQuotaBytes) {
    return {
      evictModelIds: [],
      retainedModelIds: cachedRecords.map((r) => r.modelId),
      bytesBefore,
      bytesAfter: bytesBefore,
      reclaimedBytes: 0,
      withinBudget: true,
    };
  }

  // Evict stale (non-manifest) records oldest-first, then active records oldest-first only if still over budget.
  const sortedCandidates = [...cachedRecords].sort((a, b) => {
    const aPinned = activeIds.has(a.modelId) ? 1 : 0;
    const bPinned = activeIds.has(b.modelId) ? 1 : 0;
    if (aPinned !== bPinned) return aPinned - bPinned;
    return a.lastUsedAtMs - b.lastUsedAtMs;
  });

  let remainingBytes = bytesBefore;
  const evictSet = new Set<string>();
  const evictModelIds: string[] = [];

  for (const candidate of sortedCandidates) {
    if (remainingBytes <= maxQuotaBytes) break;
    evictSet.add(candidate.modelId);
    evictModelIds.push(candidate.modelId);
    remainingBytes -= candidate.byteSize;
  }

  const retainedModelIds = cachedRecords
    .filter((rec) => !evictSet.has(rec.modelId))
    .map((rec) => rec.modelId);

  return {
    evictModelIds,
    retainedModelIds,
    bytesBefore,
    bytesAfter: remainingBytes,
    reclaimedBytes: bytesBefore - remainingBytes,
    withinBudget: remainingBytes <= maxQuotaBytes,
  };
}

/**
 * Estimates total edge bundle warm-up latency (network transfer + runtime session init).
 */
export function estimateBundleWarmupTimeMs(
  modelsToFetch: readonly CachedModelArtifactDescriptor[],
  effectiveBandwidthMbps: number,
  backend: EdgeExecutionBackend
): number {
  if (!Number.isFinite(effectiveBandwidthMbps) || effectiveBandwidthMbps <= 0) {
    throw new Error('effectiveBandwidthMbps must be a positive finite number.');
  }

  const totalBytes = modelsToFetch.reduce((sum, m) => sum + m.byteSize, 0);
  const bitsPerMs = effectiveBandwidthMbps * 1_000;
  const transferMs = totalBytes > 0 ? (totalBytes * 8) / bitsPerMs : 0;
  const sessionInitMs = modelsToFetch.length * BACKEND_INIT_OVERHEAD_MS[backend];

  return Math.round(transferMs + sessionInitMs);
}
