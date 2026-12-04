import { describe, expect, it, vi } from 'vitest';
import {
  BidirectionalStreamBridge,
  type WebSocketLike,
} from '../lib/bidirectionalStreamBridge';
import {
  HAND_LANDMARK_FEATURE_DIM,
  type TemporalLandmarkFrame,
  type TemporalWindowConfig,
} from '../lib/temporalSequenceSchema';
import { TemporalSignStreamPipeline } from '../lib/temporalStreamPipeline';

function makeFrame(
  frameIndex: number,
  timestampMs: number,
  amplitude = 0.1
): TemporalLandmarkFrame {
  const vec = new Float32Array(HAND_LANDMARK_FEATURE_DIM);
  for (let i = 0; i < HAND_LANDMARK_FEATURE_DIM; i++) {
    vec[i] = amplitude * ((i % 3) + 1) + frameIndex * 0.01;
  }
  return {
    frameIndex,
    timestampMs,
    handedness: 'Right',
    detectionConfidence: 0.96,
    normalizedVector: vec,
  };
}

function createMockSocket(): WebSocketLike & { sentPayloads: string[] } {
  const sentPayloads: string[] = [];
  return {
    readyState: 1,
    sentPayloads,
    send(data) {
      if (typeof data === 'string') {
        sentPayloads.push(data);
      }
    },
    close() {
      this.readyState = 3;
    },
    onopen: null,
    onmessage: null,
    onerror: null,
    onclose: null,
  };
}

const TEST_WINDOW_CONFIG: TemporalWindowConfig = {
  windowSize: 6,
  strideFrames: 2,
  minActiveFrames: 3,
  maxFrameGapMs: 250,
  paddingMode: 'zero_pad_head',
};

describe('TemporalSignStreamPipeline', () => {
  it('buffers frames, dispatches tensors on stride, and emits committed segments over WebSocket', () => {
    const socket = createMockSocket();
    const bridge = new BidirectionalStreamBridge({ heartbeatIntervalMs: 60_000 });
    bridge.connect(() => socket);
    socket.onopen?.({});

    const predictor = vi.fn(() => ({ gloss: 'hello', confidence: 0.95 }));
    const pipeline = new TemporalSignStreamPipeline({
      sessionId: 'sess-1',
      windowConfig: TEST_WINDOW_CONFIG,
      bridge,
      predictor,
    });

    // Frames 0 and 1 are below minActiveFrames (3)
    expect(pipeline.ingestFrame(makeFrame(0, 1000)).tensorDispatched).toBe(false);
    expect(pipeline.ingestFrame(makeFrame(1, 1040)).tensorDispatched).toBe(false);

    // Frame 2 hits minActiveFrames and emits first tensor + instant-commits 'HELLO'
    const third = pipeline.ingestFrame(makeFrame(2, 1080));
    expect(third.tensorDispatched).toBe(true);
    expect(third.committedSegment?.gloss).toBe('HELLO');
    expect(third.sentOverSocket).toBe(true);
    expect(predictor).toHaveBeenCalledTimes(1);

    // Bridge dialogue and outbound socket payload are synchronized
    const dialogue = bridge.getMessages();
    expect(dialogue).toHaveLength(1);
    expect(dialogue[0]).toMatchObject({
      participant: 'signer',
      text: 'HELLO',
      isFinal: true,
      rawGloss: ['HELLO'],
    });
    expect(socket.sentPayloads).toHaveLength(1);
    expect(JSON.parse(socket.sentPayloads[0])).toMatchObject({
      type: 'sign',
      text: 'HELLO',
      gloss: ['HELLO'],
    });

    bridge.disconnect();
  });

  it('tracks bounded motion energy history and resets ring buffer on maxFrameGapMs gap', () => {
    const pipeline = new TemporalSignStreamPipeline({
      sessionId: 'sess-gap',
      windowConfig: TEST_WINDOW_CONFIG,
      maxMotionHistory: 4,
    });

    pipeline.ingestFrame(makeFrame(0, 100, 0.1));
    pipeline.ingestFrame(makeFrame(1, 140, 0.2));
    pipeline.ingestFrame(makeFrame(2, 180, 0.3));

    const gapResult = pipeline.ingestFrame(makeFrame(3, 600, 0.4));
    expect(gapResult.resetTriggered).toBe(true);
    expect(pipeline.getSnapshot().assemblyState.activeWindowFrames).toBe(1);

    // Push additional frames to verify bounded motionHistory
    pipeline.ingestFrame(makeFrame(4, 640, 0.5));
    pipeline.ingestFrame(makeFrame(5, 680, 0.6));
    const snap = pipeline.getSnapshot();
    expect(snap.motionHistory.length).toBeLessThanOrEqual(4);
    expect(snap.motionEnergy).toBeGreaterThan(0);
  });

  it('suppresses duplicate socket broadcasts for identical segment predictions and supports reset', () => {
    const socket = createMockSocket();
    const bridge = new BidirectionalStreamBridge({ heartbeatIntervalMs: 60_000 });
    bridge.connect(() => socket);
    socket.onopen?.({});

    const pipeline = new TemporalSignStreamPipeline({
      sessionId: 'sess-dedup',
      windowConfig: TEST_WINDOW_CONFIG,
      bridge,
    });

    const first = pipeline.ingestWindowPrediction({
      gloss: 'THANK_YOU',
      confidence: 0.94,
      startFrame: 0,
      endFrame: 5,
      startTimestampMs: 1000,
      endTimestampMs: 1200,
    });
    expect(first.segment?.gloss).toBe('THANK_YOU');
    expect(first.sentOverSocket).toBe(true);

    // Repeating exact same frame/timestamp window must not double-send over WebSocket
    const duplicate = pipeline.ingestWindowPrediction({
      gloss: 'THANK_YOU',
      confidence: 0.94,
      startFrame: 0,
      endFrame: 5,
      startTimestampMs: 1000,
      endTimestampMs: 1200,
    });
    expect(duplicate.sentOverSocket).toBe(false);
    expect(socket.sentPayloads).toHaveLength(1);

    pipeline.reset();
    const resetSnap = pipeline.getSnapshot();
    expect(resetSnap.committedTranscript).toBe('');
    expect(resetSnap.motionHistory).toHaveLength(0);
    expect(resetSnap.emittedSegmentCount).toBe(0);

    bridge.disconnect();
  });

  it('handles null predictions, disconnected sockets, and syncLocalBridgeDialogue=false cleanly', () => {
    const closedSocket = createMockSocket();
    closedSocket.readyState = 3; // CLOSED
    const bridge = new BidirectionalStreamBridge({ heartbeatIntervalMs: 60_000 });
    bridge.connect(() => closedSocket);

    const nullPredictor = vi.fn(() => null);
    const pipeline = new TemporalSignStreamPipeline({
      sessionId: 'sess-null-pred',
      windowConfig: TEST_WINDOW_CONFIG,
      bridge,
      predictor: nullPredictor,
      syncLocalBridgeDialogue: false,
      maxMotionHistory: 2, // Clamped internally to minimum of 4
    });

    pipeline.ingestFrame(makeFrame(0, 100));
    pipeline.ingestFrame(makeFrame(1, 140));
    const third = pipeline.ingestFrame(makeFrame(2, 180));
    expect(third.tensorDispatched).toBe(true);
    expect(third.committedSegment).toBeNull();
    expect(third.sentOverSocket).toBe(false);

    // Direct async window prediction below instantCommitConfidence (0.92) stays pending on 1st window
    const pending = pipeline.ingestWindowPrediction({
      gloss: 'water',
      confidence: 0.91,
      startFrame: 0,
      endFrame: 2,
      startTimestampMs: 100,
      endTimestampMs: 180,
    });
    expect(pending.segment).toBeNull();
    expect(pipeline.getSnapshot().assemblyState.pendingGloss).toBe('WATER');

    // Second window commits via stabilityWindows=2, while closed socket & syncLocalBridgeDialogue=false skip bridge emissions
    const committed = pipeline.ingestWindowPrediction({
      gloss: 'water',
      confidence: 0.91,
      startFrame: 1,
      endFrame: 3,
      startTimestampMs: 140,
      endTimestampMs: 220,
    });
    expect(committed.segment?.gloss).toBe('WATER');
    expect(committed.sentOverSocket).toBe(false);
    expect(closedSocket.sentPayloads).toHaveLength(0);
    expect(bridge.getMessages()).toHaveLength(0);

    // Push 3 more frames (total 6) to verify maxMotionHistory clamps to 4, not 2
    pipeline.ingestFrame(makeFrame(3, 220));
    pipeline.ingestFrame(makeFrame(4, 260));
    pipeline.ingestFrame(makeFrame(5, 300));
    expect(pipeline.getSnapshot().motionHistory).toHaveLength(4);

    bridge.disconnect();
  });

  it('assembles multi-gloss continuous phrase transcripts across stride cadences', () => {
    const socket = createMockSocket();
    const bridge = new BidirectionalStreamBridge({ heartbeatIntervalMs: 60_000 });
    bridge.connect(() => socket);
    socket.onopen?.({});

    let callIdx = 0;
    const sequence = [
      { gloss: 'hello', confidence: 0.96 },
      { gloss: 'please', confidence: 0.92 },
    ];
    const predictor = vi.fn(() => sequence[callIdx++] ?? null);

    const pipeline = new TemporalSignStreamPipeline({
      sessionId: 'sess-multi',
      windowConfig: TEST_WINDOW_CONFIG,
      bridge,
      predictor,
    });

    // Frames 0..2 -> first tensor dispatch ('HELLO'), frame 3 -> stride wait, frame 4 -> second dispatch ('PLEASE')
    pipeline.ingestFrame(makeFrame(0, 100));
    pipeline.ingestFrame(makeFrame(1, 140));
    const first = pipeline.ingestFrame(makeFrame(2, 180));
    expect(first.committedSegment?.gloss).toBe('HELLO');

    const strideWait = pipeline.ingestFrame(makeFrame(3, 220));
    expect(strideWait.tensorDispatched).toBe(false);

    const second = pipeline.ingestFrame(makeFrame(4, 260));
    expect(second.tensorDispatched).toBe(true);
    expect(second.committedSegment?.gloss).toBe('PLEASE');

    const snap = pipeline.getSnapshot();
    expect(snap.committedTranscript).toBe('HELLO PLEASE');
    expect(snap.emittedSegmentCount).toBe(2);
    expect(socket.sentPayloads).toHaveLength(2);

    bridge.disconnect();
  });
});
