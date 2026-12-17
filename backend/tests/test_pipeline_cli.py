from pathlib import Path

from pipeline.cli import build_score_from_notes, transcribe_file_to_score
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


def test_build_score_6_8_sync_points_and_tuning_ignores_short_glitches():
    notes = [
        # Short <50ms sub-E2 glitch that should be cleaned before tuning detection
        RawNote(pitch=36, start_sec=0.0, end_sec=0.02, confidence=0.9),
        RawNote(pitch=57, start_sec=0.2, end_sec=0.5, confidence=0.9),
        RawNote(pitch=60, start_sec=0.5, end_sec=0.8, confidence=0.9),
        RawNote(pitch=62, start_sec=0.8, end_sec=1.1, confidence=0.9),
        RawNote(pitch=64, start_sec=1.1, end_sec=1.4, confidence=0.9),
        RawNote(pitch=67, start_sec=1.6, end_sec=2.0, confidence=0.9),
    ]
    score = build_score_from_notes(
        notes,
        title="six-eight",
        bpm=120.0,
        time_signature=(6, 8),
    )
    assert score.tuning == [40, 45, 50, 55, 59, 64]
    assert len(score.sync_points) >= 2
    # In 6/8 at 120 BPM, 1 bar = 6 eighth notes = 3 quarter notes = 1.5 sec
    assert score.sync_points[1].time_sec == 1.5


def test_build_score_preserves_solo_double_stop_end_to_end():
    notes = [
        RawNote(pitch=60, start_sec=0.00, end_sec=0.35, confidence=0.9),
        RawNote(pitch=64, start_sec=0.03, end_sec=0.35, confidence=0.9),
        RawNote(pitch=67, start_sec=0.50, end_sec=0.85, confidence=0.9),
        RawNote(pitch=69, start_sec=1.00, end_sec=1.35, confidence=0.9),
        RawNote(pitch=72, start_sec=1.50, end_sec=1.85, confidence=0.9),
    ]
    score = build_score_from_notes(notes, title="double-stop", bpm=120.0)
    first_beat_pitches = [n.pitch for n in score.tracks[0].bars[0].beats[0].notes]
    assert sorted(first_beat_pitches) == [60, 64]


def test_build_score_validates_position_lock_and_anchor_fret():
    import pytest

    notes = [
        RawNote(pitch=60 + i, start_sec=i * 0.25, end_sec=i * 0.25 + 0.2, confidence=0.9)
        for i in range(6)
    ]
    with pytest.raises(ValueError, match="anchor_fret is required"):
        build_score_from_notes(notes, title="missing-anchor", bpm=120.0, fret_mode="position_lock")
    with pytest.raises(ValueError, match="between 0 and 20"):
        build_score_from_notes(notes, title="bad-anchor", bpm=120.0, fret_mode="position_lock", anchor_fret=25)
