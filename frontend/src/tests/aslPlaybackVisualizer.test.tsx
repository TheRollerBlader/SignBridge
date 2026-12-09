import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { AslPlaybackVisualizer } from '../components/AslPlaybackVisualizer';
import { buildSpeechToSignPlaybackPlan } from '../lib/aslPlaybackSchema';
import type { SignGlossSequence } from '../lib/signGlossTypes';
import type { SignVocabularyEntry } from '../lib/vocabularyStore';

function makeHandVector(offsetX: number): number[] {
  const vec = new Array<number>(63).fill(0);
  for (let i = 0; i < 21; i++) {
    vec[i * 3] = offsetX + (i % 5) * 0.04;
    vec[i * 3 + 1] = -Math.floor(i / 5) * 0.05;
    vec[i * 3 + 2] = 0.01 * (i % 3);
  }
  return vec;
}

describe('AslPlaybackVisualizer', () => {
  const sequence: SignGlossSequence = {
    sequenceId: 'seq-ui-1',
    englishTranslation: 'Hello friend',
    confidence: 0.95,
    verified: true,
    tokens: [
      { id: 't1', gloss: 'HELLO', type: 'lexical', durationMs: 400, nonManual: 'yn_q' },
      { id: 't2', gloss: 'FRIEND', type: 'lexical', durationMs: 400, nonManual: 'neutral' },
    ],
  };

  const vocabulary: SignVocabularyEntry[] = [
    {
      id: 'v-hello',
      term: 'hello',
      gloss: 'HELLO',
      category: 'phrase',
      keyframeVectors: [makeHandVector(0.1), makeHandVector(0.25)],
      lastSyncedAt: 1000,
    },
  ];

  it('renders empty state cleanly when plan has no timeline items', () => {
    const emptyPlan = buildSpeechToSignPlaybackPlan(
      { sequenceId: 'seq-empty', englishTranslation: '', confidence: 1, verified: true, tokens: [] },
      []
    );

    render(<AslPlaybackVisualizer plan={emptyPlan} />);

    expect(
      screen.getByRole('region', { name: /speech to asl playback visualizer/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/no gloss tokens scheduled/i)).toBeInTheDocument();
    expect(screen.getByText(/neutral rest pose/i)).toBeInTheDocument();
  });

  it('renders hand skeleton, missing-gloss badge, and seeks across glosses & co-articulation', () => {
    const onTimeChange = vi.fn();
    const onSelectItem = vi.fn();
    const plan = buildSpeechToSignPlaybackPlan(sequence, vocabulary, { interSignGapMs: 100 });

    render(
      <AslPlaybackVisualizer
        plan={plan}
        initialTimeMs={150}
        onTimeChange={onTimeChange}
        onSelectItem={onSelectItem}
      />
    );

    expect(screen.getByText('"Hello friend"')).toBeInTheDocument();
    expect(screen.getByTestId('active-gloss-badge')).toHaveTextContent('HELLO');
    expect(screen.getByText(/1 fingerspell fallback/i)).toBeInTheDocument();

    const svg = screen.getByRole('img', { name: /asl avatar hand pose for hello/i });
    expect(svg.querySelectorAll('line').length).toBeGreaterThan(10);

    // Scrub into the inter-sign co-articulation gap (400..500ms)
    const scrubber = screen.getByRole('slider', { name: /asl playback timeline scrubber/i });
    fireEvent.change(scrubber, { target: { value: '450' } });
    expect(screen.getByTestId('active-gloss-badge')).toHaveTextContent('CO-ARTICULATION');
    expect(onTimeChange).toHaveBeenCalledWith(450);

    // Click FRIEND gloss chip to jump directly to its startMs (500ms)
    fireEvent.click(screen.getByRole('button', { name: /friend/i }));
    expect(screen.getByTestId('active-gloss-badge')).toHaveTextContent('FRIEND');
    expect(onSelectItem).toHaveBeenCalledWith(plan.items[1]);
  });

  it('toggles play/pause and resets to 0.00s', () => {
    const plan = buildSpeechToSignPlaybackPlan(sequence, vocabulary);
    render(<AslPlaybackVisualizer plan={plan} initialTimeMs={200} />);

    const playBtn = screen.getByRole('button', { name: /^play$/i });
    fireEvent.click(playBtn);
    expect(screen.getByRole('button', { name: /^pause$/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /^reset$/i }));
    expect(screen.getByRole('button', { name: /^play$/i })).toBeInTheDocument();
    expect(screen.getByText(/0\.00s \/ 0\.92s/i)).toBeInTheDocument();
  });
});
