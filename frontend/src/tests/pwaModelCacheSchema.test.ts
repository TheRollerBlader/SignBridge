import { describe, expect, it } from 'vitest';
import {
  evaluateOfflineCacheReadiness,
  isCachedModelArtifactDescriptor,
  isOfflineBundleManifest,
  isValidSha256Hex,
  selectPreferredEdgeBackend,
  type OfflineBundleManifest,
} from '../lib/pwaModelCacheSchema';

const SAMPLE_SHA = 'a'.repeat(64);

const SAMPLE_MANIFEST: OfflineBundleManifest = {
  manifestVersion: '1.2.0',
  generatedAtIso: '2026-12-14T14:00:00Z',
  vocabularyBundleVersion: '2026.12',
  vocabularyEntryCount: 250,
  minQuotaBytes: 12_000_000,
  models: [
    {
      modelId: 'asl-fingerspelling-int8',
      version: '2.1.0',
      format: 'onnx_int8',
      assetUrl: '/models/asl_fingerspelling_int8.onnx',
      sha256Checksum: SAMPLE_SHA,
      byteSize: 4_200_000,
      supportedBackends: ['webgpu', 'webgl', 'wasm'],
      inputShape: [1, 63],
      labelCount: 28,
      cacheTier: 'cache_api',
    },
    {
      modelId: 'wlasl-temporal-stgcn',
      version: '1.0.4',
      format: 'onnx_fp32',
      assetUrl: '/models/wlasl_stgcn.onnx',
      sha256Checksum: '0123456789abcdef'.repeat(4),
      byteSize: 7_400_000,
      supportedBackends: ['webgl', 'wasm'],
      inputShape: [30, 63],
      labelCount: 2000,
      cacheTier: 'indexeddb',
    },
  ],
};

describe('pwaModelCacheSchema', () => {
  it('validates SHA-256 digests and model artifact descriptors', () => {
    expect(isValidSha256Hex(SAMPLE_SHA)).toBe(true);
    expect(isValidSha256Hex('not-a-sha')).toBe(false);
    expect(isCachedModelArtifactDescriptor(SAMPLE_MANIFEST.models[0])).toBe(true);
    expect(
      isCachedModelArtifactDescriptor({
        ...SAMPLE_MANIFEST.models[0],
        byteSize: -5,
      })
    ).toBe(false);
    expect(isOfflineBundleManifest(SAMPLE_MANIFEST)).toBe(true);
  });

  it('selects the highest shared execution backend across models', () => {
    expect(selectPreferredEdgeBackend(SAMPLE_MANIFEST.models, ['webgpu', 'webgl', 'wasm'])).toBe(
      'webgl'
    );
    expect(selectPreferredEdgeBackend([SAMPLE_MANIFEST.models[0]], ['webgpu', 'wasm'])).toBe(
      'webgpu'
    );
    expect(selectPreferredEdgeBackend(SAMPLE_MANIFEST.models, ['wasm'])).toBe('wasm');
  });

  it('evaluates offline cache readiness, missing models, and quota margin', () => {
    const readyReport = evaluateOfflineCacheReadiness(SAMPLE_MANIFEST, {
      cachedModelIds: ['asl-fingerspelling-int8', 'wlasl-temporal-stgcn'],
      cachedVocabCount: 280,
      availableQuotaBytes: 32_000_000,
    });
    expect(readyReport.readyForOfflineInference).toBe(true);
    expect(readyReport.missingModelIds).toEqual([]);
    expect(readyReport.totalRequiredModelBytes).toBe(11_600_000);
    expect(readyReport.quotaMarginBytes).toBe(20_000_000);
    expect(readyReport.recommendedBackend).toBe('webgl');

    const degradedReport = evaluateOfflineCacheReadiness(SAMPLE_MANIFEST, {
      cachedModelIds: ['asl-fingerspelling-int8'],
      cachedVocabCount: 120,
      availableQuotaBytes: 8_000_000,
    });
    expect(degradedReport.readyForOfflineInference).toBe(false);
    expect(degradedReport.missingModelIds).toEqual(['wlasl-temporal-stgcn']);
    expect(degradedReport.vocabSynced).toBe(false);
    expect(degradedReport.quotaMarginBytes).toBe(-4_000_000);
  });
});
