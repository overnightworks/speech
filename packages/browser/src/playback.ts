export type PlaybackEnd =
  /** `playedSeconds`: the seconds of the sound the output played, read from the player's AudioContext clock and never more than the sound's length. After a page stall around the start call (see `PlaybackStart.contextTime`) it reads ahead of what was heard by up to the blocked time. A "played" sound played its full length; one that never started played 0. */
  | { readonly kind: "played"; readonly playedSeconds: number }
  | { readonly kind: "stopped"; readonly playedSeconds: number } // stop() or close(); a stop() ends the playing sound once its edge is over
  | { readonly kind: "muted"; readonly playedSeconds: number } // setMuted(true), or a sound handed over while muted
  | { readonly kind: "refused" } // no user activation, or resume() refused
  | { readonly kind: "failed" }; // the fetch, the decode or a streamed body failed

export type PlaybackStart =
  /** `contextTime`: the time on `context`'s clock (`currentTime`) at which the sound's first sample plays, to within one render quantum, unless the page's task is blocked around the player's start call for longer than the output's lead (the larger of `baseLatency` and one render quantum); then the first sample plays later than `contextTime`, by up to the time the task was blocked. It places only the sound's first sample: a streamed sound's later chunk starts when it arrives if that is later than the one before ends, so the start plus a timing runs early after a stall. `Playback.playedSeconds()` reads how far the sound has played. `context` is the AudioContext the sound plays on. */
  | { readonly kind: "playing"; readonly contextTime: number; readonly context: AudioContext }
  | { readonly kind: "ended" }; // the sound ended first, so it has no start

/**
 * How `Player.pauseAt` ended. It resolves once, when the player is held (the suspend has landed) or at once when no hold comes:
 * - `held`: the player holds, silent, and `playedSeconds` is the sound's read at the hold point: the position the call gave
 *   when it was ahead, else where the hold landed. It is what `Playback.playedSeconds()` reads while held and what a
 *   `stop()`, `setMuted(true)` or `close()` after the hold reports;
 * - `held_after_end`: the target ended on its own before the position (it ended, failed or was refused, or its stream
 *   ended or failed first, or the position was at its end), and the player holds at the next point: before the next
 *   waiting sound, or at once inside the next sound when that already plays;
 * - `overtaken`: the hold the call asked for will not come: a newer `pauseAt`, `resume()`, `stop()`, `setMuted(true)` or
 *   `close()` came first, the target was stopped or muted, a `stop()` of it is in flight, or it is not this player's.
 */
export type Held =
  | { readonly kind: "held"; readonly playedSeconds: number }
  | { readonly kind: "held_after_end" }
  | { readonly kind: "overtaken" };

export interface Playback {
  /** Resolves once and never rejects: "playing" with the sound's start when its source starts on a running context, "ended" when it ended first. */
  readonly started: Promise<PlaybackStart>;
  /** Resolves once and never rejects, with how the sound ended. A streamed body that breaks off ends "failed" where it broke. */
  readonly ended: Promise<PlaybackEnd>;
  /**
   * The seconds of the sound the output has played by now, on the same clock and unit as `PlaybackEnd.playedSeconds`, so
   * an app adds no start to it. After a page stall around the start call (see `PlaybackStart.contextTime`) it reads ahead of what was heard by up to the blocked time. It is 0 before the sound starts, stands still while the output waits for a late chunk
   * and while paused, and reads the end's `playedSeconds` once the sound has ended (0 for a refused one, and for a failed one that never started; a failed one that played keeps what it played). While the sound is held (`pause()` or `pauseAt()`) it reads
   * the hold point: where the volume's fade to silence ended, which is the position a `pauseAt` gave when it was ahead. The
   * context runs on silently until the suspend lands, and the read does not follow it; after `resume()` it jumps forward by
   * that run-on and never steps back. Never throws.
   */
  playedSeconds(): number;
}
