import { describe, it, expect, vi } from 'vitest';
import { BidirectionalStreamBridge } from '../lib/bidirectionalStreamBridge';
import {
  SpeechToAslIngestBridge,
  buildPlaybackPlanFromTranscript,
  transcriptToGlossSequence,
} from '../lib/speechToAslIngestBridge';
import type { SignVocabularyEntry } from '../lib/vocabularyStore';

function makeHandVector(offset: number): number[] {
  return Array.from({ length: 63 }, (_, i) => Number((offset + (i % 3) * 0.05).toFixed(3)));
}

const SAMPLE_VOCAB: SignVocabularyEntry[] = [
  {
    id: 'v-hello',
    term: 'hello',
    gloss: 'HELLO',
    category: 'phrase',
    keyframeVectors: [makeHandVector(0.1), makeHandVector(0.2)],
    lastSyncedAt: 1000,
  },
  {
    id: 'v-help',
    term: 'help',
    gloss: 'HELP',
    category: 'word',
    keyframeVectors: [makeHandVector(0.3)],
    lastSyncedAt: 1000,
  },
];

describe('speechToAslIngestBridge', () => {
  it('normalizes English transcripts into ASL gloss tokens with non-manual markers', () => {
    const seq = transcriptToGlossSequence('Where are you going?', {
      sequenceId: 'seq-q1',
      knownGlosses: new Set(['GOING']),
    });

    expect(seq.sequenceId).toBe('seq-q1');
    expect(seq.tokens.map((t) => t.gloss)).toEqual(['WHERE', 'IX:2', 'GOING']);
    expect(seq.tokens[1].type).toBe('index');
    expect(seq.tokens[2].nonManual).toBe('wh_q');
  });

  it('compiles a SpeechToSignPlaybackPlan directly from a transcript and tracks missing glosses', () => {
    const plan = buildPlaybackPlanFromTranscript('Hello, I need help', SAMPLE_VOCAB, {
      sequenceId: 'seq-plan-1',
      defaultTokenDurationMs: 400,
      interSignGapMs: 50,
    });

    expect(plan.items).toHaveLength(4);
    expect(plan.items[0].source).toBe('vocabulary');
    expect(plan.items[3].source).toBe('vocabulary');
    expect(plan.missingGlosses).toEqual(['IX:1', 'NEED']);
    expect(plan.totalDurationMs).toBe(4 * 400 + 3 * 50);
  });

  it('subscribes to BidirectionalStreamBridge and compiles finalized speaker chunks only by default', () => {
    const stream = new BidirectionalStreamBridge();
    const ingestBridge = new SpeechToAslIngestBridge({ vocabulary: SAMPLE_VOCAB });
    const received: string[] = [];
    ingestBridge.subscribe((snap) => received.push(snap.transcript));

    const detach = ingestBridge.attachToStreamBridge(stream);
    stream.ingestSpeechChunk('spk-1', 'Hello', false, 0.7);
    expect(received).toHaveLength(0);

    stream.ingestSpeechChunk('spk-1', 'Hello help', true, 0.96);
    expect(received).toEqual(['Hello help']);
    expect(ingestBridge.getLatestSnapshot()?.plan.items.map((i) => i.token.gloss)).toEqual([
      'HELLO',
      'HELP',
    ]);

    detach();
  });

  it('uses remote gloss translation endpoint when available and falls back cleanly on network error', async () => {
    const okFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        confidence: 0.97,
        tokens: [{ id: 'r1', gloss: 'HELLO', type: 'lexical', nonManual: 'affirmation' }],
      }),
    });

    const bridge = new SpeechToAslIngestBridge({
      vocabulary: SAMPLE_VOCAB,
      fetchImpl: okFetch as unknown as typeof fetch,
    });
    const remoteSnap = await bridge.translateAndIngest('Hello there', 'msg-remote');
    expect(okFetch).toHaveBeenCalledTimes(1);
    expect(remoteSnap.sequence.verified).toBe(true);
    expect(remoteSnap.plan.items[0].token.gloss).toBe('HELLO');

    const failFetch = vi.fn().mockRejectedValue(new Error('offline'));
    const fallbackBridge = new SpeechToAslIngestBridge({
      vocabulary: SAMPLE_VOCAB,
      fetchImpl: failFetch as unknown as typeof fetch,
    });
    const fallbackSnap = await fallbackBridge.translateAndIngest('Need help', 'msg-fallback');
    expect(fallbackSnap.sequence.verified).toBe(false);
    expect(fallbackSnap.plan.items.map((i) => i.token.gloss)).toEqual(['NEED', 'HELP']);
  });
});
