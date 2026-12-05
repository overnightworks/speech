// Generated from speech_client.realtime_wire, speech_client.relay and speech_client.wav_framing by scripts/generate_browser_wire.py. Do not edit.
// Rewrite it with: uv run --locked python scripts/generate_browser_wire.py

export const SAMPLE_RATE = 24000;
export const SAMPLE_BYTES = 2;
export const CHANNELS = 1;
export const HOP_FRAME_SAMPLES = 2400;
export const HOP_FRAME_BYTES = 4800;
export const FULL_SCALE = 32768;
export const STREAMING_DATA_SIZE = 4294967295;
export const RIFF_TAG = "RIFF";
export const WAVE_TAG = "WAVE";

export const HopClose = {
  NORMAL: 1000,
  TEXT_FRAME: 4400,
  FRAME_TOO_LARGE: 4413,
  OVER_CAP: 4507,
  BUSY: 4429,
  PAST_DEADLINE: 4504,
  SERVICE_FAILED: 4502,
} as const;

export type HopClose = (typeof HopClose)[keyof typeof HopClose];
