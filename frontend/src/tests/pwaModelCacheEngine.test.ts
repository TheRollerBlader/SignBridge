import { describe, expect, it } from 'vitest';
import {
  computeSha256Hex,
  diffOfflineBundleManifest,
  estimateBundleWarmupTimeMs,
  planOfflineCacheEviction,
  verifyCachedModelChecksum,
  type CachedArtifactRecord,
} from '../lib/pwaModelCacheEngine';
import type {
  CachedModelArtifactDescriptor,
  OfflineBundleManifest,
} from '../lib/pwaModelCacheSchema';

const MODEL_A_BYTES = new TextEncoder().encode('signbridge-asl-alphabet-int8-weights');
const MODEL_B_BYTES = new TextEncoder().encode('signbridge-wlasl-temporal-fp32-weights');

async function buildDescriptor(
  id: string,
  version: string,
  bytes: Uint8Array
): Promise<CachedModelArtifactDescriptor> {
  const sha = await computeSha256Hex(bytes);
  return {
    modelId: id,
    version,
    format: 'onnx_int8',
    assetUrl: `/models/${id}-${version}.onnx`,
    sha256Checksum: sha,
    byteSize: bytes.byteLength,
    supportedBackends: ['webgpu', 'webgl', 'wasm'],
    inputShape: [1, 63],
    labelCount: 28,
    cacheTier: 'indexeddb',
  };
}

describe('pwaModelCacheEngine', () => {
  it('verifies valid and corrupted ONNX model byte payloads via SHA-256', async () => {
    const desc = await buildDescriptor('asl-fingerspell', 'v1.2.0', MODEL_A_BYTES);

    const ok = await verifyCachedModelChecksum(desc, MODEL_A_BYTES);
    expect(ok.valid).toBe(true);
    expect(ok.actualByteSize).toBe(MODEL_A_BYTES.byteLength);

    const tampered = new Uint8Array(MODEL_A_BYTES);
    tampered[0] ^= 0xff;
    const badDigest = await verifyCachedModelChecksum(desc, tampered);
    expect(badDigest.valid).toBe(false);
    expect(badDigest.reason).toContain('SHA-256');

    const badSize = await verifyCachedModelChecksum(desc, MODEL_A_BYTES.slice(0, 8));
    expect(badSize.valid).toBe(false);
    expect(badSize.reason).toContain('Byte size mismatch');
  });

  it('computes incremental manifest download and purge deltas', async () => {
    const descA = await buildDescriptor('asl-fingerspell', 'v1.2.0', MODEL_A_BYTES);
    const descB = await buildDescriptor('wlasl-temporal', 'v2.0.0', MODEL_B_BYTES);

    const manifest: OfflineBundleManifest = {
      manifestVersion: '2026.12.15',
      generatedAtIso: '2026-12-15T12:00:00.000Z',
      vocabularyBundleVersion: '2026.12',
      vocabularyEntryCount: 500,
      minQuotaBytes: 1024,
      models: [descA, descB],
    };

    const cached: CachedArtifactRecord[] = [
      {
        modelId: 'asl-fingerspell',
        version: 'v1.2.0',
        sha256Checksum: descA.sha256Checksum,
        byteSize: descA.byteSize,
        lastUsedAtMs: 1000,
      },
      {
        modelId: 'legacy-landmark-v0',
        version: 'v0.9.0',
        sha256Checksum: 'a'.repeat(64),
        byteSize: 2048,
        lastUsedAtMs: 500,
      },
    ];

    const diff = diffOfflineBundleManifest(cached, manifest);
    expect(diff.unchangedModelIds).toEqual(['asl-fingerspell']);
    expect(diff.toDownload.map((m) => m.modelId)).toEqual(['wlasl-temporal']);
    expect(diff.toPurgeModelIds).toEqual(['legacy-landmark-v0']);
    expect(diff.downloadBytes).toBe(MODEL_B_BYTES.byteLength);
    expect(diff.reclaimableBytes).toBe(2048);
  });

  it('evicts stale LRU artifacts before manifest-pinned models and estimates warmup latency', async () => {
    const descA = await buildDescriptor('asl-fingerspell', 'v1.2.0', MODEL_A_BYTES);
    const manifest: OfflineBundleManifest = {
      manifestVersion: '2026.12.15',
      generatedAtIso: '2026-12-15T12:00:00.000Z',
      vocabularyBundleVersion: '2026.12',
      vocabularyEntryCount: 500,
      minQuotaBytes: 64,
      models: [descA],
    };

    const cached: CachedArtifactRecord[] = [
      {
        modelId: 'asl-fingerspell',
        version: 'v1.2.0',
        sha256Checksum: descA.sha256Checksum,
        byteSize: 400,
        lastUsedAtMs: 100, // Oldest timestamp, but pinned by active manifest
      },
      {
        modelId: 'stale-model-1',
        version: 'v0.1.0',
        sha256Checksum: 'b'.repeat(64),
        byteSize: 300,
        lastUsedAtMs: 200,
      },
      {
        modelId: 'stale-model-2',
        version: 'v0.2.0',
        sha256Checksum: 'c'.repeat(64),
        byteSize: 350,
        lastUsedAtMs: 300,
      },
    ];

    const plan = planOfflineCacheEviction(cached, manifest, 500);
    expect(plan.evictModelIds).toEqual(['stale-model-1', 'stale-model-2']);
    expect(plan.retainedModelIds).toEqual(['asl-fingerspell']);
    expect(plan.bytesAfter).toBe(400);
    expect(plan.withinBudget).toBe(true);

    const warmupMs = estimateBundleWarmupTimeMs(
      [{ ...descA, byteSize: 1_000_000 }],
      10,
      'webgpu'
    );
    expect(warmupMs).toBe(980);
  });
});
