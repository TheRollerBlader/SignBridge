import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { ContinuousPhraseTimeline } from '../components/ContinuousPhraseTimeline';
import type { PhraseAssemblyState } from '../lib/temporalSequenceSchema';

describe('ContinuousPhraseTimeline', () => {
  it('renders idle state when no frames or segments are present', () => {
    const idleState: PhraseAssemblyState = {
      sessionId: 'sess-idle',
      activeWindowFrames: 0,
      committedSegments: [],
      pendingGloss: null,
      updatedAtMs: 0,
    };

    render(<ContinuousPhraseTimeline state={idleState} />);

    expect(screen.getByRole('region', { name: /continuous phrase timeline/i })).toBeInTheDocument();
    expect(screen.getByText('sess-idle')).toBeInTheDocument();
    expect(screen.getByText(/awaiting continuous sign frames/i)).toBeInTheDocument();
    expect(screen.getByRole('progressbar', { name: /temporal window buffer readiness/i })).toHaveAttribute(
      'aria-valuenow',
      '0'
    );
  });

  it('displays pending gloss, buffer progress, and motion energy sparkline while buffering', () => {
    const bufferingState: PhraseAssemblyState = {
      sessionId: 'sess-buf',
      activeWindowFrames: 15,
      committedSegments: [],
      pendingGloss: 'THANK_YOU',
      updatedAtMs: 500,
    };

    render(
      <ContinuousPhraseTimeline
        state={bufferingState}
        windowCapacity={30}
        motionEnergy={0.075}
        motionHistory={[0.02, 0.05, 0.075]}
      />
    );

    expect(screen.getByText('PENDING: THANK_YOU')).toBeInTheDocument();
    expect(screen.getByText('50%')).toBeInTheDocument();
    expect(screen.getByLabelText('Motion energy sparkline')).toBeInTheDocument();
    expect(screen.getByText(/buffering landmark windows/i)).toBeInTheDocument();
  });

  it('renders committed transcript, proportional timeline, and triggers segment/clear callbacks', () => {
    const onSelect = vi.fn();
    const onClear = vi.fn();
    const activeState: PhraseAssemblyState = {
      sessionId: 'sess-live',
      activeWindowFrames: 30,
      pendingGloss: null,
      updatedAtMs: 1850,
      committedSegments: [
        {
          segmentId: 'sess-live-seg-1',
          gloss: 'HELLO',
          startFrame: 0,
          endFrame: 29,
          startTimestampMs: 0,
          endTimestampMs: 900,
          confidence: 0.94,
        },
        {
          segmentId: 'sess-live-seg-2',
          gloss: 'WORLD',
          startFrame: 30,
          endFrame: 59,
          startTimestampMs: 950,
          endTimestampMs: 1850,
          confidence: 0.82,
        },
      ],
    };

    render(
      <ContinuousPhraseTimeline
        state={activeState}
        selectedSegmentId="sess-live-seg-1"
        onSelectSegment={onSelect}
        onClearPhrase={onClear}
      />
    );

    expect(screen.getByText('HELLO WORLD')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /proportional sign segment timeline/i })).toBeInTheDocument();

    const worldBtn = screen.getByRole('button', { name: /world/i });
    fireEvent.click(worldBtn);
    expect(onSelect).toHaveBeenCalledWith(activeState.committedSegments[1]);

    fireEvent.click(screen.getByRole('button', { name: /clear phrase/i }));
    expect(onClear).toHaveBeenCalledTimes(1);
  });
});
