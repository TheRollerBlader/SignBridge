import type { BidirectionalStreamBridge } from './bidirectionalStreamBridge';
import {
  ContinuousPhraseAssembler,
  TemporalFrameRingBuffer,
  type PhraseAssemblerConfig,
  type WindowPredictionInput,
} from './temporalPhraseAssembler';
import {
  DEFAULT_TEMPORAL_WINDOW_CONFIG,
  type ContinuousSignSegment,
  type PhraseAssemblyState,
  type TemporalLandmarkFrame,
  type TemporalWindowConfig,
  type TemporalWindowTensor,
} from './temporalSequenceSchema';

export interface TemporalWindowPrediction {
  readonly gloss: string;
  readonly confidence: number;
}

export type TemporalTensorPredictor = (
  tensor: TemporalWindowTensor
) => TemporalWindowPrediction | null;

export interface TemporalStreamPipelineOptions {
  readonly sessionId: string;
  readonly windowConfig?: TemporalWindowConfig;
  readonly assemblerConfig?: Partial<PhraseAssemblerConfig>;
  readonly bridge?: BidirectionalStreamBridge;
  readonly predictor?: TemporalTensorPredictor;
  readonly maxMotionHistory?: number;
  readonly syncLocalBridgeDialogue?: boolean;
}

export interface TemporalPipelineSnapshot {
  readonly assemblyState: PhraseAssemblyState;
  readonly motionEnergy: number;
  readonly motionHistory: readonly number[];
  readonly windowCapacity: number;
  readonly committedTranscript: string;
  readonly emittedSegmentCount: number;
}

export interface FrameIngestResult {
  readonly resetTriggered: boolean;
  readonly tensorDispatched: boolean;
  readonly committedSegment: ContinuousSignSegment | null;
  readonly sentOverSocket: boolean;
}

/**
 * End-to-end client-side ingestion pipeline connecting MediaPipe landmark frames,
 * TemporalFrameRingBuffer [1, T, 63] tensor assembly, ContinuousPhraseAssembler,
 * and BidirectionalStreamBridge WebSocket / dialogue synchronization.
 */
export class TemporalSignStreamPipeline {
  private readonly windowConfig: TemporalWindowConfig;
  private readonly ringBuffer: TemporalFrameRingBuffer;
  private readonly assembler: ContinuousPhraseAssembler;
  private readonly bridge?: BidirectionalStreamBridge;
  private readonly predictor?: TemporalTensorPredictor;
  private readonly maxMotionHistory: number;
  private readonly syncLocalBridgeDialogue: boolean;

  private readonly motionHistory: number[] = [];
  private readonly emittedSignatures = new Map<string, string>();
  private windowStartFrame = 0;
  private windowEndFrame = 0;
  private latestMotionEnergy = 0;

  constructor(options: TemporalStreamPipelineOptions) {
    this.windowConfig = options.windowConfig ?? DEFAULT_TEMPORAL_WINDOW_CONFIG;
    this.ringBuffer = new TemporalFrameRingBuffer(this.windowConfig);
    this.assembler = new ContinuousPhraseAssembler(
      options.sessionId,
      options.assemblerConfig
    );
    this.bridge = options.bridge;
    this.predictor = options.predictor;
    this.maxMotionHistory = Math.max(4, options.maxMotionHistory ?? 24);
    this.syncLocalBridgeDialogue = options.syncLocalBridgeDialogue ?? true;
  }

  /**
   * Ingests one normalized hand-landmark frame, emits a [1, T, 63] tensor when the
   * stride cadence is reached, and propagates newly committed segments to the bridge.
   */
  public ingestFrame(frame: TemporalLandmarkFrame): FrameIngestResult {
    const { resetTriggered } = this.ringBuffer.push(frame);
    if (resetTriggered || this.ringBuffer.length === 1) {
      this.windowStartFrame = frame.frameIndex;
    }
    this.windowEndFrame = frame.frameIndex;

    const energy = Number(this.ringBuffer.getMotionEnergy().toFixed(4));
    this.latestMotionEnergy = energy;
    this.motionHistory.push(energy);
    if (this.motionHistory.length > this.maxMotionHistory) {
      this.motionHistory.shift();
    }

    const tensor = this.ringBuffer.extractTensor();
    if (!tensor) {
      return {
        resetTriggered,
        tensorDispatched: false,
        committedSegment: null,
        sentOverSocket: false,
      };
    }

    const prediction = this.predictor ? this.predictor(tensor) : null;
    if (!prediction) {
      return {
        resetTriggered,
        tensorDispatched: true,
        committedSegment: null,
        sentOverSocket: false,
      };
    }

    const { segment, sentOverSocket } = this.ingestWindowPrediction({
      gloss: prediction.gloss,
      confidence: prediction.confidence,
      startFrame: this.windowStartFrame,
      endFrame: this.windowEndFrame,
      startTimestampMs: tensor.startTimestampMs,
      endTimestampMs: tensor.endTimestampMs,
    });

    return {
      resetTriggered,
      tensorDispatched: true,
      committedSegment: segment,
      sentOverSocket,
    };
  }

  /**
   * Accepts an asynchronous prediction (e.g. from ONNX Web Worker) and synchronizes
   * any newly committed or merged gloss segment with BidirectionalStreamBridge.
   */
  public ingestWindowPrediction(prediction: WindowPredictionInput): {
    segment: ContinuousSignSegment | null;
    sentOverSocket: boolean;
  } {
    const segment = this.assembler.ingestWindowPrediction(
      prediction,
      this.ringBuffer.length
    );
    if (!segment) {
      return { segment: null, sentOverSocket: false };
    }

    const signature = `${segment.gloss}:${segment.endFrame}:${segment.endTimestampMs}`;
    if (this.emittedSignatures.get(segment.segmentId) === signature) {
      return { segment, sentOverSocket: false };
    }
    this.emittedSignatures.set(segment.segmentId, signature);

    let sentOverSocket = false;
    if (this.bridge) {
      if (this.syncLocalBridgeDialogue) {
        this.bridge.ingestSignPrediction(
          segment.segmentId,
          segment.gloss,
          segment.confidence,
          true,
          [segment.gloss]
        );
      }
      sentOverSocket = this.bridge.sendSignEvent(
        segment.gloss,
        segment.confidence,
        [segment.gloss]
      );
    }

    return { segment, sentOverSocket };
  }

  public getSnapshot(): TemporalPipelineSnapshot {
    return {
      assemblyState: this.assembler.getState(this.ringBuffer.length),
      motionEnergy: this.latestMotionEnergy,
      motionHistory: [...this.motionHistory],
      windowCapacity: this.windowConfig.windowSize,
      committedTranscript: this.assembler.formatGlossTranscript(),
      emittedSegmentCount: this.emittedSignatures.size,
    };
  }

  public reset(): void {
    this.ringBuffer.clear();
    this.assembler.reset();
    this.motionHistory.length = 0;
    this.emittedSignatures.clear();
    this.windowStartFrame = 0;
    this.windowEndFrame = 0;
    this.latestMotionEnergy = 0;
  }
}
