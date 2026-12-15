export default function App() {
  return (
    <div className="min-h-screen bg-[#111214] text-zinc-100 flex items-center justify-center p-6">
      <div className="max-w-md w-full border border-[#272a30] bg-[#181a1d] rounded-md p-6">
        <div className="text-xs font-mono uppercase tracking-wider text-cyan-400 mb-2">
          Phase 0 · Setup Ready
        </div>
        <h1 className="text-lg font-semibold text-zinc-100 mb-2">
          Guitar Transcribe App
        </h1>
        <p className="text-sm text-zinc-400">
          React + TypeScript + Tailwind CSS + alphaTab scaffold is verified.
          Phase 1 will replace this screen with the dark Songsterr-style tab
          player and live SVG fretboard.
        </p>
      </div>
    </div>
  )
}
