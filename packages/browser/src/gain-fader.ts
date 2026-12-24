/**
 * The edge of every volume change but mute, close and one nobody can hear: a step of the volume is a click, a linear
 * ramp of this length is not heard as one, and it is short enough to read as "at once".
 */
export const FADE_SECONDS = 0.03;

/** The ramp the gain is on: where it starts and ends up, and when on the context's clock it starts and ends. */
interface Ramp {
  readonly from: number;
  readonly target: number;
  readonly startsAt: number;
  readonly endsAt: number;
}

/** Where the linear ramp is at `time` of the context's clock. */
function levelAt(ramp: Ramp, time: number): number {
  return ramp.from + ((ramp.target - ramp.from) * (time - ramp.startsAt)) / (ramp.endsAt - ramp.startsAt);
}

/** One GainNode of the player and every change of its volume: the ramp it is on, the fade that numbers the changes and the point it is back to 1 from. */
export class GainFader {
  readonly node: GainNode;
  readonly #context: AudioContext;
  #ramp: Ramp | undefined;
  // The context time the volume is back to 1 from: no sound starts under the stop's ramp before it.
  #restoredAt = 0;
  // Every call that sets the volume bumps the fade; a wait that began in an older one is overtaken.
  #fade = 0;

  constructor(context: AudioContext, output: AudioNode) {
    this.#context = context;
    this.node = context.createGain();
    this.node.connect(output);
  }

  /** The number of the latest volume change. */
  get fade(): number {
    return this.#fade;
  }

  /** The context time the volume is back to 1 from. */
  get restoredAt(): number {
    return this.#restoredAt;
  }

  /** Whether the ramp the gain is on ends after `time` of the context's clock. */
  rampsPast(time: number): boolean {
    return this.#ramp !== undefined && time < this.#ramp.endsAt;
  }

  /** Starts a new fade without touching the gain, so that every wait of an older one is overtaken; returns its number. */
  supersede(): number {
    return ++this.#fade;
  }

  /** The volume at once, for mute and for a change nobody can hear: no ramp, and no older ramp left to override it. */
  setVolume(volume: number): void {
    this.#fade += 1;
    this.#ramp = undefined;
    this.node.gain.cancelScheduledValues(this.#context.currentTime);
    this.node.gain.value = volume;
  }

  /** A ramp still on its way ends at its target now: for where nobody can hear it end. */
  completeRamp(): void {
    if (this.#ramp !== undefined) {
      this.setVolume(this.#ramp.target);
    }
  }

  /**
   * The volume back to 1 from `time` on, the end of a stop's edge. The stopped source's `ended` can reach the page
   * while the render thread is still on the quantum that holds the source's last samples; a volume set at once would
   * apply to them as a click, one set on the timeline at the ramp's end leaves them under the ramp.
   */
  restoreVolumeAt(time: number): void {
    this.#fade += 1;
    this.#ramp = undefined;
    this.#restoredAt = time;
    this.node.gain.setValueAtTime(1, time);
  }

  /**
   * Ramps the gain from where it is to `target` and returns the context time the ramp ends at. A ramp already on its
   * way to `target` stays, so that a sound stopped at the end of it is cut where the volume is 0; one still ahead does not
   * count, so a `pause()` or `stop()` while a `pauseAt` waits gets its own edge. Firefox lacks
   * cancelAndHoldAtTime, so the ramp starts from the value the gain reads.
   */
  rampTo(target: number): number {
    const now = this.#context.currentTime;
    if (this.#ramp?.target === target && this.#ramp.startsAt <= now && this.#ramp.endsAt > now) {
      return this.#ramp.endsAt;
    }
    const param = this.node.gain;
    const from = param.value;
    const endsAt = now + FADE_SECONDS;
    this.#rejoinAt(now, from);
    param.linearRampToValueAtTime(target, endsAt);
    this.#ramp = { from, target, startsAt: now, endsAt };
    return endsAt;
  }

  /**
   * The fade to 0 that ends at `endsAt` on the audio clock. It starts from full volume, or from where a ramp up that
   * is still on its way reaches at its start: a step to 1 inside that ramp would click.
   */
  fadeAhead(endsAt: number): void {
    const startsAt = endsAt - FADE_SECONDS;
    const param = this.node.gain;
    const rising = this.#ramp?.target === 1 && this.#ramp.endsAt > startsAt ? this.#ramp : undefined;
    const from = rising === undefined ? 1 : levelAt(rising, startsAt);
    if (rising === undefined) {
      param.setValueAtTime(from, startsAt);
    } else {
      this.#rejoinAt(startsAt, from);
    }
    param.linearRampToValueAtTime(0, endsAt);
    this.#ramp = { from, target: 0, startsAt, endsAt };
  }

  /**
   * Replaces what is scheduled from `time` on by a ramp that reaches `level` there. A ramp and not a set value:
   * `time` times the sample rate can round to above its frame, and a set value then leaves that one sample at the
   * level of the set before it, where a ramp runs through it.
   */
  #rejoinAt(time: number, level: number): void {
    this.node.gain.cancelScheduledValues(time);
    this.node.gain.linearRampToValueAtTime(level, time);
  }
}
