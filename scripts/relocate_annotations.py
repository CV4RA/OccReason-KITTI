"""Point an archived QA manifest at a local SemanticKITTI installation."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


SENSOR_PATHS = {
    "rgb_image_2": ("image_2", ".png"),
    "voxel_input_bin": ("voxels", ".bin"),
    "voxel_label": ("voxels", ".label"),
    "voxel_occluded": ("voxels", ".occluded"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Archived .jsonl or .jsonl.gz")
    parser.add_argument("output", type=Path, help="Destination .jsonl")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--require", nargs="*", choices=SENSOR_PATHS, default=[])
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Choose a destination distinct from the source archive.")
    sequences = args.data_root.resolve() / "dataset" / "sequences"
    if args.require and not sequences.is_dir():
        parser.error(f"Missing SemanticKITTI sequence directory: {sequences}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    open_source = gzip.open if args.source.suffix == ".gz" else open
    checked = set()
    count = 0
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=args.output.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            with open_source(args.source, "rt", encoding="utf-8-sig") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    sequence, frame = str(record["sequence_id"]), str(record["frame_id"])
                    if not (sequence.isascii() and sequence.isdigit()
                            and frame.isascii() and frame.isdigit()):
                        raise ValueError(f"Invalid sequence or frame on line {line_number}")
                    inputs = record["inputs"]
                    for key, (directory, extension) in SENSOR_PATHS.items():
                        path = sequences / sequence.zfill(2) / directory / (frame.zfill(6) + extension)
                        if key in args.require and path not in checked:
                            if not path.is_file():
                                raise FileNotFoundError(path)
                            checked.add(path)
                        inputs[key] = path.as_posix()
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
            if not count:
                raise ValueError("The source has no annotation records.")
            output.close()
            temporary.replace(args.output)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
    print(f"Relocated {count:,} records to {args.output}")


if __name__ == "__main__":
    main()
