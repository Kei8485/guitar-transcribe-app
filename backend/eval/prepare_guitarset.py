from __future__ import annotations

import argparse
import json
from pathlib import Path


def export_guitarset_subset(
    output_dir: Path,
    *,
    num_solo: int = 5,
    num_comp: int = 5,
) -> list[str]:
    """Export a balanced solo/comp GuitarSet subset from HF shard 0000.parquet into .wav + .jams."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    parquet_path = hf_hub_download(
        "jhartquist/guitarset",
        "data/train/0000.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(
        parquet_path,
        columns=["track_id", "style", "tempo_bpm", "key", "mode", "audio_mono_mic", "notes"],
    )

    audio_dir = output_dir / "audio"
    jams_dir = output_dir / "jams"
    audio_dir.mkdir(parents=True, exist_ok=True)
    jams_dir.mkdir(parents=True, exist_ok=True)

    exported: list[str] = []
    solo_left = num_solo
    comp_left = num_comp

    for i in range(table.num_rows):
        style = str(table["style"][i].as_py())
        if style == "solo" and solo_left <= 0:
            continue
        if style == "comp" and comp_left <= 0:
            continue

        track_id = str(table["track_id"][i].as_py())
        audio_obj = table["audio_mono_mic"][i].as_py()
        notes_list = table["notes"][i].as_py()

        wav_bytes = audio_obj["bytes"]
        (audio_dir / f"{track_id}.wav").write_bytes(wav_bytes)

        # Write standard GuitarSet-compatible JAMS JSON
        jams_data = {
            "file_metadata": {
                "title": track_id,
                "style": style,
                "tempo_bpm": table["tempo_bpm"][i].as_py(),
                "key": table["key"][i].as_py(),
                "mode": table["mode"][i].as_py(),
            },
            "annotations": [
                {
                    "namespace": "note_midi",
                    "data": [
                        {
                            "time": float(n["onset_s"]),
                            "duration": max(0.01, float(n["offset_s"]) - float(n["onset_s"])),
                            "value": float(n["midi"]),
                        }
                        for n in notes_list
                    ],
                }
            ],
        }
        (jams_dir / f"{track_id}.jams").write_text(json.dumps(jams_data, indent=2), encoding="utf-8")
        exported.append(track_id)

        if style == "solo":
            solo_left -= 1
        elif style == "comp":
            comp_left -= 1
        if solo_left <= 0 and comp_left <= 0:
            break

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GuitarSet evaluation subset from HF parquet")
    parser.add_argument("--out", type=Path, default=Path("eval/data/guitarset"))
    parser.add_argument("--solo", type=int, default=5)
    parser.add_argument("--comp", type=int, default=5)
    args = parser.parse_args()
    tracks = export_guitarset_subset(args.out, num_solo=args.solo, num_comp=args.comp)
    print(f"Exported {len(tracks)} GuitarSet tracks to {args.out}:")
    for t in tracks:
        print(f"  - {t}")


if __name__ == "__main__":
    main()
