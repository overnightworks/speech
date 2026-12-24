const HEARD_THRESHOLD = 0.005;

// Runs on the render thread, so `currentFrame` makes each onset exact to one sample of the context's clock.
// Each render quantum also reports its peak, with the context time it starts at: the output's envelope. And its spike,
// how far a sample lies outside the range of the two beside it, which only a constant signal keeps at zero.
registerProcessor(
  "ear",
  class extends AudioWorkletProcessor {
    silent = true;
    // The last two samples of the quanta before.
    before = [0, 0];

    constructor() {
      super();
      // The page's fence: the echo follows every report posted before it.
      this.port.onmessage = ({ data }) => this.port.postMessage(data);
    }

    process(inputs, outputs) {
      const samples = inputs[0][0] ?? [];
      const first = samples.findIndex((value) => Math.abs(value) > HEARD_THRESHOLD);
      if (first >= 0 && this.silent) this.port.postMessage({ onset: (currentFrame + first) / sampleRate });
      this.silent = first < 0;
      // The last sample of a quantum is judged with the next one, which holds the sample after it.
      const joined = [...this.before, ...samples];
      this.before = joined.slice(-2);
      const spike = joined.slice(1, -1).reduce((worst, value, index) => {
        const [left, right] = [joined[index], joined[index + 2]];
        return Math.max(worst, value - Math.max(left, right), Math.min(left, right) - value);
      }, 0);
      this.port.postMessage({ quantum: currentFrame / sampleRate, peak: samples.reduce((peak, value) => Math.max(peak, Math.abs(value)), 0), spike });
      inputs[0].forEach((channel, index) => outputs[0][index]?.set(channel));
      return true;
    }
  },
);
