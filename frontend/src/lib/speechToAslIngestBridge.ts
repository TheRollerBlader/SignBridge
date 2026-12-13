/**
 * Live Speech-to-ASL Ingest & Playback Integration Bridge for SignBridge.
 *
 * Connects live speech transcripts (Gemini Live captions, HTTP gloss translation
 * endpoints, and BidirectionalStreamBridge `speaker` messages) to the reciprocal
 * `SpeechToSignPlaybackPlan` compiler and `AslPlaybackVisualizer` UI.
 */

import {
  buildSpeechToSignPlaybackPlan,
  type BuildPlaybackPlanOptions,
  type SpeechToSignPlaybackPlan,
} from './aslPlaybackSchema';
import type { BidirectionalStreamBridge, DialogueMessage } from './bidirectionalStreamBridge';
import type {
  GlossTokenType,
  NonManualMarker,
  SignGlossSequence,
  SignGlossToken,
} from './signGlossTypes';
import type { SignVocabularyEntry } from './vocabularyStore';

const STOP_WORDS = new Set([
  'a',
  'an',
  'the',
  'is',
  'are',
  'am',
  'was',
  'were',
  'be',
  'been',
  'being',
  'to',
  'of',
]);

const WH_WORDS = new Set(['who', 'what', 'where', 'when', 'why', 'which', 'how']);
const NEGATION_WORDS = new Set([
  'not',
  'never',
  'no',
  'none',
  "don't",
  "doesn't",
  "didn't",
  "can't",
  "won't",
  "isn't",
  "aren't",
]);

const PRONOUN_INDEX_MAP: Readonly<Record<string, string>> = {
  i: 'IX:1',
  me: 'IX:1',
  my: 'IX:1',
  you: 'IX:2',
  your: 'IX:2',
  we: 'IX:1P',
  us: 'IX:1P',
  they: 'IX:3P',
  them: 'IX:3P',
};

export interface TranscriptToGlossOptions {
  readonly sequenceId?: string;
  readonly confidence?: number;
  readonly verified?: boolean;
  readonly defaultTokenDurationMs?: number;
  readonly knownGlosses?: ReadonlySet<string>;
}

export interface SpeechToAslBridgeSnapshot {
  readonly sourceMessageId: string | null;
  readonly transcript: string;
  readonly sequence: SignGlossSequence;
  readonly plan: SpeechToSignPlaybackPlan;
  readonly updatedAtMs: number;
}

export interface SpeechToAslIngestBridgeConfig {
  readonly vocabulary?: readonly SignVocabularyEntry[] | ReadonlyMap<string, SignVocabularyEntry>;
  readonly vocabularyLoader?: () => Promise<readonly SignVocabularyEntry[]>;
  readonly planOptions?: BuildPlaybackPlanOptions;
  readonly includeDrafts?: boolean;
  readonly glossEndpoint?: string;
  readonly fetchImpl?: typeof fetch;
}

function normalizeVocabularySet(
  vocabulary?: readonly SignVocabularyEntry[] | ReadonlyMap<string, SignVocabularyEntry>
): Set<string> {
  const set = new Set<string>();
  if (!vocabulary) return set;
  const entries = Array.isArray(vocabulary) ? vocabulary : Array.from(vocabulary.values());
  for (const entry of entries) {
    const gloss = entry.gloss.trim().toUpperCase();
    if (gloss) set.add(gloss);
  }
  return set;
}

function inferSentenceNonManual(words: readonly string[], rawTranscript: string): NonManualMarker {
  const trimmed = rawTranscript.trim();
  const hasNegation = words.some((w) => NEGATION_WORDS.has(w));
  if (hasNegation) return 'negation';
  if (trimmed.endsWith('?')) {
    const startsOrContainsWh = words.some((w) => WH_WORDS.has(w));
    return startsOrContainsWh ? 'wh_q' : 'yn_q';
  }
  return 'neutral';
}

/**
 * Normalizes an English speech transcript into a structured ASL SignGlossSequence.
 */
export function transcriptToGlossSequence(
  transcript: string,
  options: TranscriptToGlossOptions = {}
): SignGlossSequence {
  const trimmed = transcript.trim();
  const sequenceId = options.sequenceId ?? `seq_${Date.now()}`;
  const confidence =
    typeof options.confidence === 'number' && Number.isFinite(options.confidence)
      ? Math.min(1, Math.max(0, options.confidence))
      : 0.9;

  if (!trimmed) {
    return {
      sequenceId,
      englishTranslation: '',
      confidence,
      verified: options.verified ?? false,
      tokens: [],
    };
  }

  const rawWords = trimmed
    .toLowerCase()
    .replace(/[^\w\s']/g, ' ')
    .split(/\s+/)
    .filter(Boolean);

  const sentenceNmm = inferSentenceNonManual(rawWords, trimmed);
  const tokens: SignGlossToken[] = [];

  for (let i = 0; i < rawWords.length; i++) {
    const raw = rawWords[i];
    if (STOP_WORDS.has(raw)) continue;

    const clean = raw.replace(/'/g, '');
    if (!clean) continue;

    const gloss = PRONOUN_INDEX_MAP[clean] ?? clean.toUpperCase();
    let type: GlossTokenType = PRONOUN_INDEX_MAP[clean] ? 'index' : 'lexical';

    if (type === 'lexical' && options.knownGlosses && !options.knownGlosses.has(gloss)) {
      type = 'fingerspell';
    }

    const tokenNmm: NonManualMarker =
      NEGATION_WORDS.has(raw) ? 'negation' : i === rawWords.length - 1 ? sentenceNmm : 'neutral';

    tokens.push({
      id: `${sequenceId}_tok_${tokens.length}`,
      gloss,
      type,
      nonManual: tokenNmm,
      durationMs: options.defaultTokenDurationMs,
    });
  }

  return {
    sequenceId,
    englishTranslation: trimmed,
    confidence,
    verified: options.verified ?? false,
    tokens,
  };
}

/**
 * Convenience helper compiling a raw English transcript directly into a SpeechToSignPlaybackPlan.
 */
export function buildPlaybackPlanFromTranscript(
  transcript: string,
  vocabulary: readonly SignVocabularyEntry[] | ReadonlyMap<string, SignVocabularyEntry>,
  options: BuildPlaybackPlanOptions & TranscriptToGlossOptions = {}
): SpeechToSignPlaybackPlan {
  const knownGlosses = options.knownGlosses ?? normalizeVocabularySet(vocabulary);
  const sequence = transcriptToGlossSequence(transcript, {
    ...options,
    knownGlosses,
  });
  return buildSpeechToSignPlaybackPlan(sequence, vocabulary, options);
}

/**
 * Stateful bridge subscribing to live dialogue streams or REST gloss translators
 * and publishing up-to-date `SpeechToSignPlaybackPlan` snapshots for UI playback.
 */
export class SpeechToAslIngestBridge {
  private vocabulary: readonly SignVocabularyEntry[] | ReadonlyMap<string, SignVocabularyEntry>;
  private readonly vocabularyLoader?: () => Promise<readonly SignVocabularyEntry[]>;
  private readonly planOptions: BuildPlaybackPlanOptions;
  private readonly includeDrafts: boolean;
  private readonly glossEndpoint: string;
  private readonly fetchImpl?: typeof fetch;
  private readonly listeners = new Set<(snapshot: SpeechToAslBridgeSnapshot) => void>();
  private latestSnapshot: SpeechToAslBridgeSnapshot | null = null;
  private lastSignature = '';
  private detachStream: (() => void) | null = null;

  constructor(config: SpeechToAslIngestBridgeConfig = {}) {
    this.vocabulary = config.vocabulary ?? [];
    this.vocabularyLoader = config.vocabularyLoader;
    this.planOptions = config.planOptions ?? {};
    this.includeDrafts = config.includeDrafts ?? false;
    this.glossEndpoint = config.glossEndpoint ?? '/api/asl/gloss';
    this.fetchImpl = config.fetchImpl ?? (typeof fetch !== 'undefined' ? fetch : undefined);
  }

  public getLatestSnapshot(): SpeechToAslBridgeSnapshot | null {
    return this.latestSnapshot;
  }

  public setVocabulary(
    vocabulary: readonly SignVocabularyEntry[] | ReadonlyMap<string, SignVocabularyEntry>
  ): void {
    this.vocabulary = vocabulary;
  }

  public async refreshVocabulary(): Promise<void> {
    if (!this.vocabularyLoader) return;
    const entries = await this.vocabularyLoader();
    this.vocabulary = entries;
  }

  public subscribe(listener: (snapshot: SpeechToAslBridgeSnapshot) => void): () => void {
    this.listeners.add(listener);
    if (this.latestSnapshot) {
      listener(this.latestSnapshot);
    }
    return () => {
      this.listeners.delete(listener);
    };
  }

  /**
   * Compiles an English transcript into a playback snapshot and notifies subscribers.
   */
  public ingestTranscript(
    transcript: string,
    metadata: { sourceMessageId?: string | null; confidence?: number; verified?: boolean } = {}
  ): SpeechToAslBridgeSnapshot {
    const knownGlosses = normalizeVocabularySet(this.vocabulary);
    const sequence = transcriptToGlossSequence(transcript, {
      sequenceId: metadata.sourceMessageId ?? undefined,
      confidence: metadata.confidence,
      verified: metadata.verified,
      knownGlosses,
    });
    const plan = buildSpeechToSignPlaybackPlan(sequence, this.vocabulary, this.planOptions);
    const snapshot: SpeechToAslBridgeSnapshot = {
      sourceMessageId: metadata.sourceMessageId ?? null,
      transcript: transcript.trim(),
      sequence,
      plan,
      updatedAtMs: Date.now(),
    };
    this.latestSnapshot = snapshot;
    for (const listener of this.listeners) {
      listener(snapshot);
    }
    return snapshot;
  }

  /**
   * Requests server-side ASL gloss translation and falls back locally if unavailable.
   */
  public async translateAndIngest(
    transcript: string,
    sourceMessageId: string | null = null
  ): Promise<SpeechToAslBridgeSnapshot> {
    const trimmed = transcript.trim();
    if (!trimmed || !this.fetchImpl) {
      return this.ingestTranscript(trimmed, { sourceMessageId });
    }

    try {
      const response = await this.fetchImpl(this.glossEndpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: trimmed }),
      });
      if (response.ok) {
        const data = (await response.json()) as {
          gloss?: string;
          tokens?: SignGlossToken[];
          confidence?: number;
        };
        if (Array.isArray(data.tokens) && data.tokens.length > 0) {
          const sequence: SignGlossSequence = {
            sequenceId: sourceMessageId ?? `remote_${Date.now()}`,
            englishTranslation: trimmed,
            confidence: typeof data.confidence === 'number' ? data.confidence : 0.92,
            verified: true,
            tokens: data.tokens,
          };
          const plan = buildSpeechToSignPlaybackPlan(sequence, this.vocabulary, this.planOptions);
          const snapshot: SpeechToAslBridgeSnapshot = {
            sourceMessageId,
            transcript: trimmed,
            sequence,
            plan,
            updatedAtMs: Date.now(),
          };
          this.latestSnapshot = snapshot;
          for (const listener of this.listeners) {
            listener(snapshot);
          }
          return snapshot;
        }
        if (typeof data.gloss === 'string' && data.gloss.trim()) {
          return this.ingestTranscript(data.gloss, {
            sourceMessageId,
            confidence: data.confidence,
            verified: true,
          });
        }
      }
    } catch {
      // Fall back to deterministic client-side gloss normalization when backend is offline.
    }

    return this.ingestTranscript(trimmed, { sourceMessageId });
  }

  /**
   * Attaches to a BidirectionalStreamBridge and compiles incoming hearing speaker messages.
   */
  public attachToStreamBridge(bridge: BidirectionalStreamBridge): () => void {
    this.detachFromStreamBridge();

    const handleMessages = (messages: DialogueMessage[]) => {
      const candidates = messages.filter(
        (m) => m.participant === 'speaker' && (this.includeDrafts || m.isFinal) && m.text.trim().length > 0
      );
      const latest = candidates[candidates.length - 1];
      if (!latest) return;

      const sig = `${latest.id}:${latest.isFinal}:${latest.text}`;
      if (sig === this.lastSignature) return;
      this.lastSignature = sig;

      this.ingestTranscript(latest.text, {
        sourceMessageId: latest.id,
        confidence: latest.confidence,
        verified: latest.isFinal,
      });
    };

    handleMessages(bridge.getMessages());
    this.detachStream = bridge.onMessagesChange(handleMessages);
    return () => this.detachFromStreamBridge();
  }

  public detachFromStreamBridge(): void {
    if (this.detachStream) {
      this.detachStream();
      this.detachStream = null;
    }
  }
}
