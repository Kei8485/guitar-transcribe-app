from pathlib import Path

from pipeline.cli import transcribe_file_to_score
from pipeline.score import RawNote, Score


def test_end_to_end_pipeline_with_mock_transcriber(tmp_path: Path):
    dummy_audio = tmp_path / "riff.wav"
    dummy_audio.write_bytes(b"RIFF0000WAVE")

    # Solo + backing chords in A minor pentatonic
    mock_notes = []
    lead_pitches = [69, 72, 74, 76, 79, 76, 74, 72]
    for i, lp in enumerate(lead_pitches):
        t = i * 0.25
        mock_notes.append(RawNote(pitch=45, start_sec=t, end_sec=t + 0.2, confidence=0.8))
        mock_notes.append(RawNote(pitch=52, start_sec=t, end_sec=t + 0.2, confidence=0.78))
        mock_notes.append(RawNote(pitch=lp, start_sec=t, end_sec=t + 0.2, confidence=0.92))

    score = transcribe_file_to_score(
        dummy_audio,
        bpm=120.0,
        transcriber=lambda _p: mock_notes,
    )

    # Validate round-trip JSON schema
    dumped = score.model_dump_json(by_alias=True, exclude_none=True)
    reloaded = Score.model_validate_json(dumped)

    assert reloaded.version == 1
    assert reloaded.title == "riff"
    assert len(reloaded.tracks) == 2
    assert reloaded.tracks[0].name == "Lead"
    assert reloaded.tracks[1].name == "Rhythm"
    assert reloaded.key is not None and reloaded.key.tonic == "A"
    assert len(reloaded.sync_points) == len(reloaded.tracks[0].bars)
