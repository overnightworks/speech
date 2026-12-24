import { HoldCall, Queued, queuedOf, Scheduled, silence, type Loaded } from "./queued.js";
import { GainFader, FADE_SECONDS } from "./gain-fader.js";
import type { Held, Playback, PlaybackEnd } from "./playback.js";
import { classify, contextTimeAt, playedBy } from "./timeline.js";
import { openSound, type PcmStream } from "./wav-stream.js";

export type { Held, Playback, PlaybackEnd, PlaybackStart } from "./playback.js";

/** A sound the app hands over: its bytes (the player decodes a copy), or the URL of the app's own route that answers one.
 * A route answering 16-bit mono PCM `audio/wav` plays while its body still arrives; every other sound plays whole. */
export type Sound = ArrayBuffer | string | URL;

export interface Player {
  /**
   * The GainNode every sound plays through, alive from `createPlayer()` to `close()`. An app reads a sentence's energy
   * by connecting an analyser of this node's own context to it. Mute silences it, `setHeard(false)` does not: that
   * switch comes after it. While paused or after close the context stops, so an analyser holds its last reading: key on
   * the player's state there, not on the reading. Calling `disconnect()` on it without arguments cuts the player's
   * output.
   */
  readonly tap: AudioNode;
  /** Queues the sound behind every earlier one and starts fetching and decoding it at once. Never throws. */
  play(sound: Sound): Playback;
  /**
   * Holds the output at once and the sounds where they are: the volume ramps to 0 over a click-free edge of a few tens
   * of milliseconds, then the context suspends. The context's clock, every scheduled sound and each start the app read
   * stay valid, a body that arrives meanwhile queues on the frozen clock, and no waiting sound starts until `resume()`; a streamed sound's first samples that arrive meanwhile report its start at `resume()`.
   * The sound that plays is held at the fade's end, its hold point (see `Playback.playedSeconds`): once that has passed
   * it does not end "played" before `resume()`, even if a late page lets its sources run out meanwhile, and no next sound
   * starts. Then `resume()` ends it "played" and starts the next, and `stop()`, `setMuted(true)` or `close()` end it at
   * the hold point. Idempotent; ignored while muted or closed; never throws.
   */
  pause(): void;
  /**
   * Holds the playing sound once its played position reaches `seconds`, as `pause()` holds: the volume ramps to 0 over
   * the same edge, ending exactly at the position on the audio clock, then the context suspends; the call resolves when
   * the suspend lands (see `Held` for each outcome). The player holds before the next waiting sound; a later
   * `resume()` plays the rest faded in, then the queue, and a later `stop()` ends the sound "stopped" at the hold point.
   * Never rejects and never throws.
   *
   * The clock is the sound's own seconds, the unit of `Playback.playedSeconds`, counted from its first sample; a word
   * mark of a speak answer counts from the answer's first sample across its sentences, so an app that plays one part of
   * an answer subtracts that part's start. A position inside a streamed sound's late chunk is its content time, not the
   * clock time the chunk's gap takes.
   * - A position well ahead holds at it: `held`, with `playedSeconds` equal to it.
   * - A position already passed, closer than one edge, negative or NaN holds at once: `held`, with where it landed.
   * - A position at or past the sound's length, within one edge of its end, or `Infinity` lets the sound end "played"
   *   and holds before the next waiting sound, which does not start: `held_after_end`. The end wins over a passed position.
   * - A position beyond the chunks that have arrived waits for them; a stream that ends or fails before it gives
   *   `held_after_end`.
   * - The target may be queued (the position counts once it plays, also while the player is paused, where the call stays
   *   pending through `resume()`); one that ended "played", "failed" or "refused" holds the sound that plays now (or the
   *   next point) and gives `held_after_end`; one that ended "stopped" or "muted", one whose `stop()` is in flight, and a
   *   playback of another player give `overtaken`.
   * - A newer `pauseAt` replaces a pending one; `resume()` cancels the pending call's fade and plays on; `stop()`,
   *   `setMuted(true)` and `close()` end the call; all give `overtaken`. `pause()` while a call waits on the playing sound
   *   holds now and the call gives `held` with where it held; a call for the held sound while paused or pausing gives
   *   `held` with the hold point's read.
   *
   * A `resume()` after the hold loses the content the context ran through, silent, between the position and the suspend:
   * at most as long as the page is late, faded in. A fade that has begun when `resume()` or `stop()` comes continues from
   * the volume it has reached.
   */
  pauseAt(playback: Playback, seconds: number): Promise<Held>;
  /**
   * Resumes the context and ramps the volume back up over the same edge: the sounds play on where they paused, and the
   * read of a held sound jumps forward by the silent run-on of a late page and never steps back. A held sound that ran out
   * meanwhile ends "played" now, and the queue plays on. Idempotent; never throws.
   */
  resume(): void;
  /**
   * Ramps the volume to 0 over the same edge, ends the playing sound as "stopped" when it is over and every waiting
   * one at once, aborting their fetches; later sounds play. A pause stays until `resume()`: while paused, the playing
   * sound ends at once, because the output is held already, at its hold point (see `Playback.playedSeconds`). Idempotent; never throws.
   */
  stop(): void;
  /** The app's mute switch. Muting ends the playing and every waiting sound as "muted" at once and aborts their fetches, and clears a pause; while muted, a sound handed over ends "muted" at once, unfetched. Idempotent; never throws. */
  setMuted(muted: boolean): void;
  /**
   * The app's switch for whether the player is heard; a new player is. `false` makes the output silent and `true`
   * audible again, while each sound's start, `playedSeconds` (what the output played, heard or not), holds and end stay
   * the same and `tap` still reads the energy. While a sound is on the output the change takes the same click-free edge.
   * A sound counts as on the output from the moment its start is reported: an app that wants none of it heard calls
   * `setHeard(false)` before that. While nothing can be heard (no sound is on the output, the player is paused or the
   * context does not run) the change is whole at once: a sound that starts later is not heard at all, or heard from its
   * first sample at full volume. An edge that a pause or a `pauseAt` hold cuts off is complete before the player sounds
   * again.
   * Limit: right after a `resume()` the page can still read the context as not running while it already renders; a change
   * in that moment is a step.
   *
   * The switch belongs to the player, not to one sound: a call while the previous sentence still plays cuts that
   * sentence's tail. Separate from mute, and mute wins; the value stays through mute, unmute, pause and stop.
   * Idempotent; ignored after close; never throws.
   */
  setHeard(heard: boolean): void;
  /** Ends every sound as "stopped" at once and closes the player's context; every later sound ends "stopped" at once. Idempotent; never throws. */
  close(): void;
}

/**
 * Creates the player: its context, `tap` and behind it the switch of `setHeard`, the only input of the output.
 *
 * Every sound plays through `tap`, in the order of the `play()` calls. The player holds no token, sends no header,
 * stores nothing and builds no node for a reader: `tap` is the GainNode it plays through. It throws only if the browser
 * cannot create an AudioContext.
 */
export function createPlayer(): Player {
  const run = new PlayerRun();
  return {
    tap: run.tap,
    play: (sound) => run.play(sound),
    pause: () => run.pause(),
    pauseAt: (playback, seconds) => run.pauseAt(playback, seconds),
    resume: () => run.resume(),
    stop: () => run.stop(),
    setMuted: (muted) => run.setMuted(muted),
    setHeard: (heard) => run.setHeard(heard),
    close: () => run.close(),
  };
}

type Interruption = "stopped" | "muted";

/** "pausing": the volume ramps to 0 and the context is not yet suspended; "paused": the context suspends or is suspended. */
type Flow = "running" | "pausing" | "paused";

const NONE = -1;
const MILLISECONDS_PER_SECOND = 1000;
/** The Web Audio render quantum; the audio graph advances in steps of this many frames. */
const RENDER_QUANTUM_FRAMES = 128;

class PlayerRun {
  readonly #context = new AudioContext();
  // The volume is two independent factors: the switch holds only whether the player is heard, and `tap`'s gain takes
  // every fade, hold, stop and mute, so none of them depends on the switch.
  readonly #heardSwitch = new GainFader(this.#context, this.#context.destination);
  readonly #gain = new GainFader(this.#context, this.#heardSwitch.node);
  #queue: Queued[] = [];
  #playing: Scheduled | undefined;
  // Stop, close and mute bump the generation; a pump run goes on only in its own.
  #generation = 0;
  #pumping = NONE;
  #muted = false;
  #closed = false;
  #flow: Flow = "running";
  // The latest resume of the context, in flight or done.
  #resuming: Promise<boolean> = Promise.resolve(true);
  // The one pauseAt waiting for its hold: a newer call replaces it.
  #call: HoldCall | undefined;

  constructor() {
    // Chromium stops rendering a node that no source feeds, and once it renders again it skips a ramp of its gain that
    // ran out meanwhile: the volume stays where the last source left it. This silent source never stops, so both gains
    // keep rendering and every ramp ends on the context's clock, whatever ends the sounds.
    const silentFeed = this.#context.createConstantSource();
    silentFeed.offset.value = 0;
    silentFeed.connect(this.#gain.node);
    silentFeed.start();
  }

  get tap(): AudioNode {
    return this.#gain.node;
  }

  play(sound: Sound): Playback {
    const item = new Queued(this);
    if (this.#closed) {
      item.end({ kind: "stopped", playedSeconds: 0 });
    } else if (this.#muted) {
      item.end({ kind: "muted", playedSeconds: 0 });
    } else {
      item.loaded = this.#load(item, sound);
      this.#queue.push(item);
      void this.#pump();
    }
    return item.playback;
  }

  pause(): void {
    if (this.#closed || this.#muted || this.#flow !== "running") {
      return;
    }
    this.#holdNow();
  }

  pauseAt(playback: Playback, seconds: number): Promise<Held> {
    const item = queuedOf.get(playback);
    if (item?.owner !== this) {
      return Promise.resolve({ kind: "overtaken" });
    }
    if (this.#call !== undefined) {
      this.#overtake(this.#call, { restoreVolume: true });
    }
    const call = new HoldCall(item, seconds);
    this.#call = call;
    item.onEnd = (end) => this.#targetEnded(call, end);
    this.#advanceCall();
    return call.result.promise;
  }

  resume(): void {
    if (this.#closed) {
      return;
    }
    // A call on a queued target stays pending through the resume; one whose hold is under way, on the sound that plays or
    // after the end of its target, gives overtaken.
    const call = this.#call;
    if (call !== undefined && (call.afterEnd || call.item === this.#playing?.item)) {
      this.#overtake(call, { restoreVolume: true });
    }
    if (this.#flow === "running") {
      return;
    }
    this.#flow = "running";
    void this.#resumeAndFadeIn(this.#gain.supersede(), this.#playing?.held);
  }

  stop(): void {
    this.#endAll("stopped", { instant: false });
  }

  setMuted(muted: boolean): void {
    const wasMuted = this.#muted;
    this.#muted = muted;
    if (muted) {
      this.#flow = "running";
      this.#gain.setVolume(0);
      this.#endAll("muted", { instant: true });
    } else if (wasMuted) {
      this.#gain.setVolume(1);
    }
  }

  setHeard(heard: boolean): void {
    const volume = heard ? 1 : 0;
    if (this.#nothingAudible()) {
      this.#heardSwitch.setVolume(volume);
    } else {
      this.#heardSwitch.rampTo(volume);
    }
  }

  close(): void {
    if (!this.#closed) {
      this.#closed = true;
      this.#gain.supersede();
      this.#endAll("stopped", { instant: true });
      void this.#context.close();
    }
  }

  /** Waits on the context's clock, where the page's timers lag, until it passes `time`; false if a later fade overtook it. */
  async #untilContextTime(time: number, fade: number): Promise<boolean> {
    if (fade !== this.#gain.fade) {
      return false;
    }
    const seconds = time - this.#context.currentTime;
    if (this.#context.state !== "running" || seconds <= 0) {
      return true;
    }
    await new Promise((resolve) => setTimeout(resolve, seconds * MILLISECONDS_PER_SECOND));
    return this.#untilContextTime(time, fade);
  }

  /** Ramps the volume up, unless a sound being stopped is to bring it back when it ends. */
  #fadeIn(): void {
    if (this.#playing?.stoppingAt === undefined) {
      this.#gain.rampTo(1);
    }
  }

  async #suspendOnceFaded(endsAt: number, fade: number): Promise<void> {
    // A suspend asked of a context that is still to run again is lost: the resume then runs it on, with the volume at 0.
    await this.#resuming;
    if (await this.#untilContextTime(endsAt, fade)) {
      this.#flow = "paused";
      // `tap` is silent or nothing renders, so nobody hears an edge of the switch end here; left to the suspend it
      // would play its rest when the player sounds again.
      this.#heardSwitch.completeRamp();
      await this.#context.suspend();
      if (this.#flow === "paused") {
        this.#landed();
      }
    }
  }

  /**
   * The one hold: the volume ramps to 0 over the edge, the sound that plays is held at the ramp's end, and the context
   * suspends there. Every hold records its hold point, so the read while held and the end a late page leaves are the
   * point's, not the suspended clock's.
   */
  #holdNow(): void {
    this.#flow = "pausing";
    const endsAt = this.#gain.rampTo(0);
    // A hold point that has passed stays: the output fell silent there, a late page notices it only now.
    if (this.#playing !== undefined && !this.#playing.heldBy(this.#context.currentTime)) {
      this.#playing.held = { at: endsAt };
    }
    if (this.#call !== undefined) {
      this.#call.scheduledOn = undefined;
    }
    void this.#suspendOnceFaded(endsAt, this.#gain.supersede());
  }

  /** The player is suspended: the call on the sound that plays is held where the sound was held, one after an end is held after it. */
  #landed(): void {
    const call = this.#call;
    if (call === undefined) {
      return;
    }
    const playing = this.#playing;
    if (playing?.item === call.item) {
      this.#settleCall(call, { kind: "held", playedSeconds: playing.read(this.#context.currentTime) });
    } else if (call.afterEnd) {
      this.#settleCall(call, { kind: "held_after_end" });
    }
  }

  #settleCall(call: HoldCall, held: Held): void {
    this.#call = undefined;
    call.item.onEnd = undefined;
    call.result.resolve(held);
  }

  /**
   * Ends the waiting call, and takes its fade off the gain's timeline if it is on it, ramping the volume back up unless
   * the switch that overtakes it sets the volume itself. A fade that has ended on the audio clock cannot be taken off:
   * the sound is held at its point, which stays: a newer `pauseAt` holds the player there, and a `resume()` plays on from it.
   */
  #overtake(call: HoldCall, { restoreVolume }: { readonly restoreVolume: boolean }): void {
    const playing = call.scheduledOn;
    if (playing !== undefined) {
      call.scheduledOn = undefined;
      const faded = playing.heldBy(this.#context.currentTime);
      if (!faded) {
        playing.held = undefined;
      }
      this.#gain.supersede();
      if (restoreVolume && this.#flow === "running") {
        if (faded) {
          this.#holdNow();
        } else {
          this.#gain.rampTo(1);
        }
      }
    }
    this.#settleCall(call, { kind: "overtaken" });
  }

  #targetEnded(call: HoldCall, end: PlaybackEnd): void {
    if (end.kind === "stopped" || end.kind === "muted") {
      this.#settleCall(call, { kind: "overtaken" });
      return;
    }
    call.afterEnd = true;
    if (this.#flow === "running") {
      this.#holdNow();
    } else if (this.#flow === "paused") {
      this.#landed();
    }
  }

  /** Looks at the waiting call again: the target may now be playing, have more chunks, or have ended. */
  #advanceCall(): void {
    const call = this.#call;
    if (call === undefined || call.scheduledOn !== undefined) {
      return;
    }
    const ended = call.item.endedAs;
    if (ended !== undefined) {
      this.#targetEnded(call, ended);
      return;
    }
    const playing = this.#playing;
    if (playing?.item !== call.item) {
      return;
    }
    if (playing.stoppingAt !== undefined) {
      this.#settleCall(call, { kind: "overtaken" });
    } else if (this.#flow === "paused") {
      this.#landed();
    } else if (this.#flow === "running") {
      const position = classify(playing.chunks, playing.bodyScheduled, call.position, this.#context.currentTime, FADE_SECONDS);
      if (position === "passed") {
        this.#holdNow();
      } else if (position === "ahead") {
        this.#fadeAhead(call, playing);
      }
    }
  }

  /** The fade to 0 that ends exactly at the position on the audio clock, then the suspend. */
  #fadeAhead(call: HoldCall, playing: Scheduled): void {
    const endsAt = contextTimeAt(playing.chunks, call.position);
    this.#gain.fadeAhead(endsAt);
    playing.held = { at: endsAt, seconds: call.position };
    call.scheduledOn = playing;
    void this.#suspendOnceFaded(endsAt, this.#gain.fade);
  }

  /** `ended` is the hold point this resume ends: a `pauseAt` thrown while the resume is in flight sets its own, which stays. */
  async #resumeAndFadeIn(fade: number, ended: Scheduled["held"]): Promise<void> {
    // A suspended context's clock stands still, so the ramp set on it starts the moment the context renders again, not
    // when the page's task that awaits the resume runs: the sounds play on where they paused, whatever the page's timing.
    this.#fadeIn();
    if (!(await this.#resume())) {
      if (fade === this.#gain.fade) {
        this.#flow = "paused";
      }
      return;
    }
    if (fade === this.#gain.fade) {
      if (this.#playing !== undefined) {
        // The hold ends once the context runs: a refused resume leaves the sound held at its point.
        if (this.#playing.held === ended) {
          this.#playing.held = undefined;
        }
        this.#announceStart(this.#playing);
        this.#settle(this.#playing);
      }
      this.#advanceCall();
      void this.#pump();
    }
  }

  async #load(item: Queued, sound: Sound): Promise<Loaded | undefined> {
    try {
      let bytes: ArrayBuffer;
      if (typeof sound === "string" || sound instanceof URL) {
        const response = await fetch(sound, { signal: item.abort.signal });
        if (!response.ok) {
          throw new Error(`the route answered ${response.status}`);
        }
        const opened = await openSound(response);
        if (opened.kind === "stream") {
          return opened;
        }
        bytes = opened.bytes;
      } else {
        bytes = sound.slice(0);
      }
      return { kind: "buffer", buffer: await this.#context.decodeAudioData(bytes) };
    } catch {
      item.end({ kind: "failed" });
      return undefined;
    }
  }

  async #pump(): Promise<void> {
    if (this.#playing !== undefined || this.#pumping === this.#generation) {
      return;
    }
    const generation = this.#generation;
    this.#pumping = generation;
    try {
      for (let head = this.#queue[0]; head !== undefined; head = this.#queue[0]) {
        const loaded = await head.loaded;
        if (!this.#isHead(generation, head) || this.#flow !== "running") {
          return;
        }
        const running = loaded !== undefined && (await this.#resume());
        // A pause that came meanwhile leaves the head waiting: its resume() pumps again.
        if (!this.#isHead(generation, head) || this.#flow !== "running") {
          return;
        }
        if (running) {
          this.#queue.shift();
          const scheduled = new Scheduled(head);
          this.#playing = scheduled;
          head.follow(() => scheduled.read(this.#context.currentTime));
          if (loaded.kind === "buffer") {
            // The whole body is scheduled before the waiting call looks at it, so that a position at the end is the end.
            scheduled.bodyScheduled = true;
            this.#schedule(scheduled, loaded.buffer, 0);
          } else {
            void this.#playStream(scheduled, loaded.stream, generation);
          }
          return;
        }
        // A failed sound has ended already; a refused one ends here. Neither blocks the next.
        head.abort.abort();
        head.end({ kind: "refused" });
        this.#queue.shift();
      }
    } finally {
      if (this.#pumping === generation) {
        this.#pumping = NONE;
      }
    }
  }

  #isHead(generation: number, item: Queued): boolean {
    return generation === this.#generation && this.#queue[0] === item;
  }

  #resume(): Promise<boolean> {
    this.#resuming = this.#resumeContext();
    return this.#resuming;
  }

  async #resumeContext(): Promise<boolean> {
    if (this.#context.state === "running") {
      return true;
    }
    // Without sticky activation a suspended context's resume() would stay pending forever.
    if (this.#context.state === "suspended" && !navigator.userActivation.hasBeenActive) {
      return false;
    }
    try {
      await this.#context.resume();
      return true;
    } catch {
      return false;
    }
  }

  /**
   * The earliest context time the player knows to lie ahead of the render thread: the page's `currentTime` lags it by
   * up to one callback buffer (`baseLatency`), so a start before this would play at a time the player cannot tell.
   */
  #earliestKnownStart(): number {
    const quantum = RENDER_QUANTUM_FRAMES / this.#context.sampleRate;
    return this.#context.currentTime + Math.max(this.#context.baseLatency, quantum);
  }

  /** Schedules the buffer on `tap` at `when` of the context's clock, or at the earliest known start if that is later; returns the start. */
  #schedule(scheduled: Scheduled, buffer: AudioBuffer, when: number): number {
    const source = this.#context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.#gain.node);
    source.onended = () => {
      scheduled.sources.delete(source);
      this.#settle(scheduled);
    };
    const start = Math.max(when, this.#earliestKnownStart(), this.#gain.restoredAt);
    scheduled.sources.set(source, start);
    source.start(start);
    scheduled.chunks.push({ start, seconds: buffer.duration });
    this.#announceStart(scheduled);
    this.#advanceCall();
    return start;
  }

  /**
   * Reports the sound's start once its first sample can play: while the player runs, or while it pauses and the
   * sample starts before the pause ramp ends. Not once it is paused, where a streamed body's first samples queue until
   * `resume()` and the sound may still end before it has played.
   */
  #announceStart(scheduled: Scheduled): void {
    const first = scheduled.chunks[0];
    if (first !== undefined && this.#context.state === "running" && this.#playsFrom(first.start)) {
      scheduled.item.begin(first.start, this.#context);
    }
  }

  #playsFrom(start: number): boolean {
    if (this.#flow === "pausing") {
      return this.#gain.rampsPast(start);
    }
    return this.#flow === "running";
  }

  /**
   * Back to back on the context's clock: each chunk starts where the one before ends, counted from the start the
   * player asked for. A stall before the start call that moves the first chunk later makes the next overlap it by up
   * to the blocked time. The page cannot tell that stall from one after the call, which leaves the first chunk on
   * time, so counting from a later clock read would turn this overlap into a gap there.
   */
  async #playStream(scheduled: Scheduled, stream: PcmStream, generation: number): Promise<void> {
    try {
      await this.#scheduleChunks(scheduled, stream, generation, 0);
    } catch {
      if (generation === this.#generation) {
        this.#playing = undefined;
        silence(scheduled);
        scheduled.item.abort.abort();
        scheduled.item.end({ kind: "failed" });
        void this.#pump();
      }
      return;
    }
    scheduled.bodyScheduled = true;
    this.#settle(scheduled);
  }

  async #scheduleChunks(
    scheduled: Scheduled,
    stream: PcmStream,
    generation: number,
    startAt: number,
  ): Promise<void> {
    const samples = await stream.next();
    if (samples === undefined || generation !== this.#generation) {
      return;
    }
    const buffer = this.#context.createBuffer(1, samples.length, stream.sampleRate);
    buffer.copyToChannel(samples, 0);
    const when = this.#schedule(scheduled, buffer, startAt);
    return this.#scheduleChunks(scheduled, stream, generation, when + buffer.duration);
  }

  #settle(scheduled: Scheduled): void {
    if (scheduled.bodyScheduled && scheduled.sources.size === 0 && this.#playing === scheduled && !scheduled.runsOutHeld()) {
      this.#playing = undefined;
      scheduled.item.end({ kind: "played", playedSeconds: playedBy(scheduled.chunks, Infinity) });
      void this.#pump();
    }
  }

  /** Whether nobody can hear a volume change now: the output is held or renders nothing, or no sound's source is scheduled. */
  #nothingAudible(): boolean {
    return this.#flow === "paused" || this.#context.state !== "running" || (this.#playing?.sources.size ?? 0) === 0;
  }

  /**
   * Ends the waiting sounds at once. The playing sound ends at once as well when `instant`, or when no one can hear
   * it. Otherwise it ends where the volume ramp reaches 0.
   */
  #endAll(kind: Interruption, { instant }: { readonly instant: boolean }): void {
    if (this.#call !== undefined) {
      this.#overtake(this.#call, { restoreVolume: false });
    }
    this.#generation += 1;
    const playing = this.#playing;
    const waiting = this.#queue;
    this.#queue = [];
    if (playing !== undefined) {
      playing.item.abort.abort();
      if (instant || this.#nothingAudible()) {
        this.#playing = undefined;
        silence(playing);
        playing.item.end({ kind, playedSeconds: playing.read(this.#context.currentTime) });
      } else if (playing.stoppingAt === undefined) {
        this.#fadeOut(playing);
      }
    }
    for (const item of waiting) {
      item.abort.abort();
      item.end({ kind, playedSeconds: 0 });
    }
  }

  /**
   * The sources that play at the ramp's end stop there on the audio clock, so that the cut is silent. One that starts
   * after it never plays, and Web Audio ends it only when its start passes, so it is dropped here.
   */
  #fadeOut(playing: Scheduled): void {
    const endsAt = this.#gain.rampTo(0);
    playing.stoppingAt = endsAt;
    for (const [source, start] of playing.sources) {
      if (start < endsAt) {
        source.onended = () => {
          playing.sources.delete(source);
          this.#endStopped(playing, endsAt);
        };
        source.stop(endsAt);
      } else {
        source.onended = null;
        source.stop();
        playing.sources.delete(source);
      }
    }
    this.#endStopped(playing, endsAt);
  }

  #endStopped(playing: Scheduled, endsAt: number): void {
    if (playing.sources.size > 0 || this.#playing !== playing) {
      return;
    }
    this.#playing = undefined;
    playing.item.end({ kind: "stopped", playedSeconds: playing.read(endsAt) });
    if (this.#flow === "running") {
      this.#gain.restoreVolumeAt(endsAt);
    }
    void this.#pump();
  }
}
