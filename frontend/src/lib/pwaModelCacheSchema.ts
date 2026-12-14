/**
 * Offline PWA Model Bundle & Vocabulary Cache Contracts for SignBridge.
 *
 * Defines strict TypeScript interfaces, runtime type guards, and quota/readiness
 * scaffolding for caching quantized ONNX Runtime Web models alongside the
 * IndexedDB ASL vocabulary store for zero-backend offline inference.
 */

export type EdgeModelFormat = 'onnx_fp32' | 'onnx_int8' | 'tflite';

export type EdgeExecutionBackend = 'webgpu' | 'webgl' | 'wasm';

export type CacheStorageTier = 'cache_api' | 'indexeddb' | 'memory';

export interface CachedModelArtifactDescriptor {
  readonly modelId: string;
  readonly version: string;
  readonly format: EdgeModelFormat;
  readonly assetUrl: string;
  readonly sha256Checksum: string;
  readonly byteSize: number;
  readonly supportedBackends: readonly EdgeExecutionBackend[];
  readonly inputShape: readonly [number, number];
  readonly labelCount: number;
  readonly cacheTier: CacheStorageTier;
}

export interface OfflineBundleManifest {
  readonly manifestVersion: string;
  readonly generatedAtIso: string;
  readonly vocabularyBundleVersion: string;
  readonly vocabularyEntryCount: number;
  readonly minQuotaBytes: number;
  readonly models: readonly CachedModelArtifactDescriptor[];
}

export interface OfflineCacheReadinessReport {
  readonly readyForOfflineInference: boolean;
  readonly missingModelIds: readonly string[];
  readonly totalRequiredModelBytes: number;
  readonly quotaMarginBytes: number;
  readonly vocabSynced: boolean;
  readonly recommendedBackend: EdgeExecutionBackend;
}

const VALID_FORMATS: readonly EdgeModelFormat[] = ['onnx_fp32', 'onnx_int8', 'tflite'];
const VALID_BACKENDS: readonly EdgeExecutionBackend[] = ['webgpu', 'webgl', 'wasm'];
const VALID_TIERS: readonly CacheStorageTier[] = ['cache_api', 'indexeddb', 'memory'];
const SHA256_HEX_RE = /^[a-f0-9]{64}$/i;

/**
 * Validates that a checksum string is a canonical 64-character hexadecimal SHA-256 digest.
 */
export function isValidSha256Hex(value: unknown): value is string {
  return typeof value === 'string' && SHA256_HEX_RE.test(value.trim());
}

/**
 * Runtime type guard for CachedModelArtifactDescriptor contracts.
 */
export function isCachedModelArtifactDescriptor(
  val: unknown
): val is CachedModelArtifactDescriptor {
  if (!val || typeof val !== 'object') return false;
  const item = val as Record<string, unknown>;

  if (typeof item.modelId !== 'string' || item.modelId.trim().length === 0) return false;
  if (typeof item.version !== 'string' || item.version.trim().length === 0) return false;
  if (!VALID_FORMATS.includes(item.format as EdgeModelFormat)) return false;
  if (typeof item.assetUrl !== 'string' || item.assetUrl.trim().length === 0) return false;
  if (!isValidSha256Hex(item.sha256Checksum)) return false;
  if (typeof item.byteSize !== 'number' || !Number.isFinite(item.byteSize) || item.byteSize <= 0) {
    return false;
  }
  if (!VALID_TIERS.includes(item.cacheTier as CacheStorageTier)) return false;
  if (
    typeof item.labelCount !== 'number' ||
    !Number.isInteger(item.labelCount) ||
    item.labelCount <= 0
  ) {
    return false;
  }

  if (
    !Array.isArray(item.inputShape) ||
    item.inputShape.length !== 2 ||
    !item.inputShape.every((d) => typeof d === 'number' && Number.isInteger(d) && d > 0)
  ) {
    return false;
  }

  if (
    !Array.isArray(item.supportedBackends) ||
    item.supportedBackends.length === 0 ||
    !item.supportedBackends.every((b) => VALID_BACKENDS.includes(b as EdgeExecutionBackend))
  ) {
    return false;
  }

  return true;
}

/**
 * Runtime type guard for OfflineBundleManifest contracts.
 */
export function isOfflineBundleManifest(val: unknown): val is OfflineBundleManifest {
  if (!val || typeof val !== 'object') return false;
  const m = val as Record<string, unknown>;

  if (typeof m.manifestVersion !== 'string' || m.manifestVersion.trim().length === 0) return false;
  if (typeof m.generatedAtIso !== 'string' || Number.isNaN(Date.parse(m.generatedAtIso))) {
    return false;
  }
  if (
    typeof m.vocabularyBundleVersion !== 'string' ||
    m.vocabularyBundleVersion.trim().length === 0
  ) {
    return false;
  }
  if (
    typeof m.vocabularyEntryCount !== 'number' ||
    !Number.isInteger(m.vocabularyEntryCount) ||
    m.vocabularyEntryCount < 0
  ) {
    return false;
  }
  if (
    typeof m.minQuotaBytes !== 'number' ||
    !Number.isFinite(m.minQuotaBytes) ||
    m.minQuotaBytes < 0
  ) {
    return false;
  }
  if (!Array.isArray(m.models) || m.models.length === 0) return false;

  return m.models.every(isCachedModelArtifactDescriptor);
}

/**
 * Selects the highest-throughput shared execution backend supported across all manifest models.
 */
export function selectPreferredEdgeBackend(
  models: readonly CachedModelArtifactDescriptor[],
  availableBackends: readonly EdgeExecutionBackend[] = ['webgpu', 'webgl', 'wasm']
): EdgeExecutionBackend {
  const priorityOrder: readonly EdgeExecutionBackend[] = ['webgpu', 'webgl', 'wasm'];
  for (const candidate of priorityOrder) {
    if (!availableBackends.includes(candidate)) continue;
    if (models.length > 0 && models.every((m) => m.supportedBackends.includes(candidate))) {
      return candidate;
    }
  }
  return 'wasm';
}

/**
 * Evaluates whether the browser's cached ONNX artifacts, vocabulary entries, and storage
 * quota satisfy the manifest requirements for offline SignBridge execution.
 */
export function evaluateOfflineCacheReadiness(
  manifest: OfflineBundleManifest,
  params: {
    readonly cachedModelIds: readonly string[];
    readonly cachedVocabCount: number;
    readonly availableQuotaBytes: number;
    readonly availableBackends?: readonly EdgeExecutionBackend[];
  }
): OfflineCacheReadinessReport {
  const cachedSet = new Set(params.cachedModelIds);
  const missingModelIds = manifest.models
    .filter((model) => !cachedSet.has(model.modelId))
    .map((model) => model.modelId);

  const totalRequiredModelBytes = manifest.models.reduce((sum, m) => sum + m.byteSize, 0);
  const requiredQuota = Math.max(manifest.minQuotaBytes, totalRequiredModelBytes);
  const quotaMarginBytes = Math.trunc(params.availableQuotaBytes - requiredQuota);
  const vocabSynced = params.cachedVocabCount >= manifest.vocabularyEntryCount;
  const recommendedBackend = selectPreferredEdgeBackend(
    manifest.models,
    params.availableBackends
  );

  return {
    readyForOfflineInference:
      missingModelIds.length === 0 && quotaMarginBytes >= 0 && vocabSynced,
    missingModelIds,
    totalRequiredModelBytes,
    quotaMarginBytes,
    vocabSynced,
    recommendedBackend,
  };
}
