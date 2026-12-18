import { describe, expect, it } from 'vitest';
import {
  diffOfflineBundleManifest,
  estimateBundleWarmupTimeMs,
  planOfflineCacheEviction,
  verifyCachedModelChecksum,
  type CachedArtifactRecord,
} from '../lib/pwaModelCacheEngine';
import {
  evaluateOfflineCacheReadiness,
  selectPreferredEdgeBackend,
  type CachedModelArtifactDescriptor,
  type OfflineBundleManifest,
} from '../lib/pwaModelCacheSchema';

function makeDescriptor(
  overrides: Partial<CachedModelArtifactDescriptor> = {}
): CachedModelArtifactDescriptor {
  return {
    modelId: 'asl-fingerspell-int8',
    version: 'v1.0.0',
    format: 'onnx_int8',
    assetUrl: '/models/asl-fingerspell-int8.onnx',
    sha256Checksum: 'a'.repeat(64),
    byteSize: 2048,
    supportedBackends: ['webgpu', 'webgl', 'wasm'],
    inputShape: [1, 63],
    labelCount: 28,
    cacheTier: 'indexeddb',
    ...overrides,
  };
}

function makeManifest(models: readonly CachedModelArtifactDescriptor[]): OfflineBundleManifest {
  return {
    manifestVersion: '2026.12.18',
    generatedAtIso: '2026-12-18T10:00:00.000Z',
    vocabularyBundleVersion: '2026.12',
    vocabularyEntryCount: 500,
    minQuotaBytes: 4096,
    models,
  };
}

describe('pwaModelCache boundary conditions & offline readiness', () => {
  it('treats uppercase SHA-256 checksums as identical and schedules re-download on version bump', () => {
    const modelA = makeDescriptor({ modelId: 'model-a', version: 'v2.0.0', sha256Checksum: 'b'.repeat(64), byteSize: 1000 });
    const modelB = makeDescriptor({ modelId: 'model-b', version: 'v1.0.0', sha256Checksum: 'c'.repeat(64), byteSize: 1500 });
    const manifest = makeManifest([modelA, modelB]);

    const cached: CachedArtifactRecord[] = [
      {
        modelId: 'model-a',
        version: 'v1.9.0', // older version must be re-downloaded
        sha256Checksum: 'b'.repeat(64),
        byteSize: 1000,
        lastUsedAtMs: 500,
      },
      {
        modelId: 'model-b',
        version: 'v1.0.0',
        sha256Checksum: 'C'.repeat(64), // uppercase digest matches case-insensitively
        byteSize: 1500,
        lastUsedAtMs: 900,
      },
    ];

    const diff = diffOfflineBundleManifest(cached, manifest);
    expect(diff.unchangedModelIds).toEqual(['model-b']);
    expect(diff.toDownload.map((m) => m.modelId)).toEqual(['model-a']);
    expect(diff.downloadBytes).toBe(1000);
    expect(diff.toPurgeModelIds).toEqual([]);
  });

  it('evicts oldest pinned models when budget remains exceeded and guards invalid quotas', () => {
    const modelA = makeDescriptor({ modelId: 'pinned-old', byteSize: 600 });
    const modelB = makeDescriptor({ modelId: 'pinned-new', byteSize: 600 });
    const manifest = makeManifest([modelA, modelB]);

    const cached: CachedArtifactRecord[] = [
      {
        modelId: 'pinned-new',
        version: 'v1.0.0',
        sha256Checksum: 'a'.repeat(64),
        byteSize: 600,
        lastUsedAtMs: 2000,
      },
      {
        modelId: 'pinned-old',
        version: 'v1.0.0',
        sha256Checksum: 'a'.repeat(64),
        byteSize: 600,
        lastUsedAtMs: 1000,
      },
    ];

    const plan = planOfflineCacheEviction(cached, manifest, 700);
    expect(plan.evictModelIds).toEqual(['pinned-old']);
    expect(plan.retainedModelIds).toEqual(['pinned-new']);
    expect(plan.bytesAfter).toBe(600);
    expect(plan.withinBudget).toBe(true);

    const zeroPlan = planOfflineCacheEviction(cached, manifest, 0);
    expect(zeroPlan.evictModelIds).toEqual(['pinned-old', 'pinned-new']);
    expect(zeroPlan.bytesAfter).toBe(0);
    expect(zeroPlan.withinBudget).toBe(true);

    expect(() => planOfflineCacheEviction(cached, manifest, -1)).toThrow();
    expect(() => planOfflineCacheEviction(cached, manifest, Number.NaN)).toThrow();
  });

  it('computes warmup latency boundaries and validates bandwidth', async () => {
    const model = makeDescriptor({ byteSize: 0 });
    expect(estimateBundleWarmupTimeMs([], 25, 'webgl')).toBe(0);
    expect(estimateBundleWarmupTimeMs([model], 25, 'webgl')).toBe(260);
    expect(estimateBundleWarmupTimeMs([model], 25, 'webgpu')).toBe(180);
    expect(estimateBundleWarmupTimeMs([model], 25, 'wasm')).toBe(120);

    expect(() => estimateBundleWarmupTimeMs([model], 0, 'wasm')).toThrow();
    expect(() => estimateBundleWarmupTimeMs([model], -5, 'wasm')).toThrow();

    const emptyCheck = await verifyCachedModelChecksum(makeDescriptor({ byteSize: 16 }), new Uint8Array(0));
    expect(emptyCheck.valid).toBe(false);
    expect(emptyCheck.actualByteSize).toBe(0);
  });

  it('resolves shared edge execution backend fallback and blocks readiness when vocab is incomplete', () => {
    const webgpuModel = makeDescriptor({ modelId: 'm1', supportedBackends: ['webgpu', 'webgl', 'wasm'], byteSize: 2048 });
    const webglOnly = makeDescriptor({ modelId: 'm2', supportedBackends: ['webgl', 'wasm'], byteSize: 2048 });

    expect(selectPreferredEdgeBackend([webgpuModel, webglOnly], ['webgpu', 'webgl', 'wasm'])).toBe('webgl');
    expect(selectPreferredEdgeBackend([webgpuModel, webglOnly], ['wasm'])).toBe('wasm');
    expect(selectPreferredEdgeBackend([], ['webgpu'])).toBe('wasm');

    const manifest = makeManifest([webgpuModel, webglOnly]);
    const incompleteVocab = evaluateOfflineCacheReadiness(manifest, {
      cachedModelIds: ['m1', 'm2'],
      cachedVocabCount: 499,
      availableQuotaBytes: 8192,
      availableBackends: ['webgpu', 'webgl', 'wasm'],
    });
    expect(incompleteVocab.readyForOfflineInference).toBe(false);
    expect(incompleteVocab.vocabSynced).toBe(false);
    expect(incompleteVocab.recommendedBackend).toBe('webgl');
    expect(incompleteVocab.quotaMarginBytes).toBe(4096);
  });
});
