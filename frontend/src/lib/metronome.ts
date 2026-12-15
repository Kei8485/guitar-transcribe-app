export type MetronomeSoundMode = 'click' | 'voice' | 'both';

class MetronomeEngine {
  private ctx: AudioContext | null = null;
  private accentBuffer: AudioBuffer | null = null;
  private beatBuffer: AudioBuffer | null = null;
  private loadingPromise: Promise<void> | null = null;

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  async preload(): Promise<void> {
    const ctx = this.ensureContext();
    if (!ctx) return;
    if (this.accentBuffer && this.beatBuffer) return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      try {
        const [accentRes, beatRes] = await Promise.all([
          fetch('/sounds/metronome-accent.wav'),
          fetch('/sounds/metronome-beat.wav'),
        ]);
        const [accentData, beatData] = await Promise.all([
          accentRes.arrayBuffer(),
          beatRes.arrayBuffer(),
        ]);
        const [accentDecoded, beatDecoded] = await Promise.all([
          ctx.decodeAudioData(accentData),
          ctx.decodeAudioData(beatData),
        ]);
        this.accentBuffer = accentDecoded;
        this.beatBuffer = beatDecoded;
      } catch {
        // Ignore preload errors; fallback oscillator or retry on next beat
      } finally {
        this.loadingPromise = null;
      }
    })();

    return this.loadingPromise;
  }

  playClick(isAccent: boolean, volume: number): void {
    if (volume <= 0) return;
    const ctx = this.ensureContext();
    if (!ctx) return;

    const buffer = isAccent ? this.accentBuffer : this.beatBuffer;
    if (!buffer) {
      void this.preload();
      return;
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;

    const gain = ctx.createGain();
    gain.gain.value = Math.max(0, Math.min(1, volume));

    source.connect(gain);
    gain.connect(ctx.destination);
    source.start(0);
  }

  playVoice(beatNumber: number, volume: number): void {
    if (volume <= 0 || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const synth = window.speechSynthesis;
    synth.cancel();

    const utter = new SpeechSynthesisUtterance(String(beatNumber));
    utter.volume = Math.max(0, Math.min(1, volume));
    utter.rate = 1.5;
    utter.pitch = beatNumber === 1 ? 1.15 : 1.0;
    synth.speak(utter);
  }

  triggerBeat(beatNumber: number, mode: MetronomeSoundMode, volume: number): void {
    const isAccent = beatNumber === 1;
    if (mode === 'click' || mode === 'both') {
      this.playClick(isAccent, volume);
    }
    if (mode === 'voice' || mode === 'both') {
      this.playVoice(beatNumber, volume);
    }
  }

  stopVoice(): void {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }
}

export const metronome = new MetronomeEngine();
