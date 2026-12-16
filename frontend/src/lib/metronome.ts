export type MetronomeSoundMode = "click" | "voice" | "both";

class MetronomeEngine {
  private ctx: AudioContext | null = null;
  private limiter: DynamicsCompressorNode | null = null;
  private accentBuffer: AudioBuffer | null = null;
  private beatBuffer: AudioBuffer | null = null;
  private voiceBuffers: Map<number, AudioBuffer> = new Map();
  private activeVoiceSource: AudioBufferSourceNode | null = null;
  private loadingPromise: Promise<void> | null = null;

  private ensureContext(): AudioContext | null {
    if (typeof window === "undefined") return null;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();

      // Peak safety limiter at -1.5dB so boosted clicks & voices hit loud and clean
      const comp = this.ctx.createDynamicsCompressor();
      comp.threshold.value = -1.5;
      comp.knee.value = 3;
      comp.ratio.value = 16;
      comp.attack.value = 0.001;
      comp.release.value = 0.05;
      comp.connect(this.ctx.destination);
      this.limiter = comp;
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  private async fetchAndDecode(
    ctx: AudioContext,
    url: string,
  ): Promise<AudioBuffer | null> {
    try {
      const res = await fetch(url);
      if (!res.ok) return null;
      const data = await res.arrayBuffer();
      return await ctx.decodeAudioData(data);
    } catch {
      return null;
    }
  }

  async preload(): Promise<void> {
    const ctx = this.ensureContext();
    if (!ctx) return;
    if (this.accentBuffer && this.beatBuffer && this.voiceBuffers.size >= 4)
      return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      try {
        const [accent, beat, ...voices] = await Promise.all([
          this.fetchAndDecode(ctx, "/sounds/metronome-accent.wav"),
          this.fetchAndDecode(ctx, "/sounds/metronome-beat.wav"),
          ...[1, 2, 3, 4, 5, 6].map((n) =>
            this.fetchAndDecode(ctx, `/sounds/voice-${n}.wav`),
          ),
        ]);
        if (accent) this.accentBuffer = accent;
        if (beat) this.beatBuffer = beat;
        voices.forEach((buf, idx) => {
          if (buf) this.voiceBuffers.set(idx + 1, buf);
        });
      } finally {
        this.loadingPromise = null;
      }
    })();

    return this.loadingPromise;
  }

  private playBuffer(
    buffer: AudioBuffer | null | undefined,
    gainLevel: number,
    isVoice = false,
  ): void {
    if (gainLevel <= 0) return;
    const ctx = this.ensureContext();
    if (!ctx) return;
    if (!buffer) {
      void this.preload();
      return;
    }

    if (isVoice) {
      this.stopVoice();
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;

    const gain = ctx.createGain();
    gain.gain.value = gainLevel;

    source.connect(gain);
    gain.connect(this.limiter ?? ctx.destination);

    if (isVoice) {
      this.activeVoiceSource = source;
      source.onended = () => {
        if (this.activeVoiceSource === source) {
          this.activeVoiceSource = null;
        }
      };
    }

    source.start(0);
  }

  playClick(isAccent: boolean, volume: number): void {
    this.playBuffer(
      isAccent ? this.accentBuffer : this.beatBuffer,
      volume * 2.4,
      false,
    );
  }

  playVoice(beatNumber: number, volume: number): void {
    const buf =
      this.voiceBuffers.get(beatNumber) ??
      this.voiceBuffers.get(((beatNumber - 1) % 4) + 1);
    this.playBuffer(buf, volume * 1.8, true);
  }

  triggerBeat(
    beatNumber: number,
    mode: MetronomeSoundMode,
    volume: number,
  ): void {
    const isAccent = beatNumber === 1;
    if (mode === "click" || mode === "both") {
      this.playClick(isAccent, volume);
    }
    if (mode === "voice" || mode === "both") {
      this.playVoice(beatNumber, volume);
    }
  }

  stopVoice(): void {
    if (this.activeVoiceSource) {
      try {
        this.activeVoiceSource.stop();
      } catch {
        // Already stopped
      }
      this.activeVoiceSource = null;
    }
  }
}

export const metronome = new MetronomeEngine();
