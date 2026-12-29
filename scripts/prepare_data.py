"""Validate benchmark files and write ID-only manifests for the shared subsets."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.runner import ALL, DEFAULT_CONFIG, atomic_write
from pdrag.data import load_questions, read_json, subset_manifest


def extract_member(archive, path, relative):
    suffix = relative.as_posix()
    alternate = relative.relative_to(relative.parts[0]).as_posix()
    with ZipFile(archive) as handle:
        members = [
            name for name in handle.namelist()
            if not name.startswith("__MACOSX/") and (
                name == suffix or name.endswith("/" + suffix)
                or name == alternate or name.endswith("/" + alternate)
            )
        ]
        if len(members) != 1:
            raise ValueError(f"Expected one copy of {relative} in {archive}, found {len(members)}")
        payload = handle.read(members[0])
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Existing file differs from the archive: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--single-archive", type=Path)
    parser.add_argument("--multi-archive", type=Path)
    parser.add_argument("--dataset", action="append", choices=ALL)
    args = parser.parse_args()
    config = read_json(args.config)
    destination = args.manifest_dir or args.data_root / "manifests"
    destination.mkdir(parents=True, exist_ok=True)

    for dataset in args.dataset or ALL:
        settings = config["datasets"][dataset]
        relative = Path(settings["path"])
        path = args.data_root / relative
        aliases = path.with_name("id_aliases.json") if dataset == "twowikihop" else None
        archive = args.single_archive if settings["rounds"] == 1 else args.multi_archive
        if archive:
            extract_member(archive, path, relative)
            if aliases and not aliases.is_file():
                extract_member(archive, aliases, relative.with_name(aliases.name))
        records = load_questions(dataset, path, expected=settings["size"], aliases_path=aliases)
        if settings["rounds"] == 1:
            recall = config["retrieval"]["recall"]
            if any(len(row.contexts) < recall for row in records):
                raise ValueError(f"{path}: each question requires {recall} offline candidate passages")
        manifest = subset_manifest(dataset, records, config["subset"])
        output = destination / f"{dataset}.json"
        if output.exists() and read_json(output) != manifest:
            raise ValueError(f"Existing manifest describes different data: {output}")
        atomic_write(output, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(f"{dataset}: {len(records)} questions, {manifest['size']} sampled into {output}")


if __name__ == "__main__":
    main()
