"""Validate the two source assets and build the local preview bank (stdlib only)."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import struct
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = ("models/rmvpe.onnx",
         "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.onnx",
         "5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd")
BANK = ("soundfonts/GeneralUser-GS.sf2",
        "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/684543d5e5efaef08d02be50dcda8d552478fa60/GeneralUser-GS.sf2",
        "9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe")
OUTPUT_HASH = "475464d498e853844185cedacee0a42c360c577f9de63333266de14f89207cb2"


def check(path, expected):
    digest = sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"Unexpected SHA-256 for {path.name}. Check the version in THIRD_PARTY.md.")


def source_asset(spec, download):
    name, url, expected = spec
    path = ROOT / name
    if not path.exists():
        if not download:
            raise SystemExit(f"Missing {name}. Supply it locally or run this script with --download.")
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", name, flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            scratch = Path(tmp) / path.name
            with urlopen(url, timeout=90) as response, scratch.open('wb') as out:
                shutil.copyfileobj(response, out)
            check(scratch, expected)
            # Install without replacing any file that appeared while downloading.
            path.hardlink_to(scratch)
    check(path, expected)
    return path


def prepare_bank(original):
    target = original.with_name("Melody-GS.sf2")
    if target.exists():
        check(target, OUTPUT_HASH)
        return
    data = bytearray(original.read_bytes())
    # GeneralUser GS 2.0.3 only. Offsets from the pgen header refer to the
    # 36 releaseVolEnv generators (operator 38) of bank 0, program 0.
    pgen = data.rindex(b'pgen')
    offsets = (48, 116, 148, 176, 200, 224, 248, 272, 344, 376, 404, 428,
               452, 476, 500, 572, 604, 632, 656, 680, 704, 728, 800, 832,
               860, 884, 908, 932, 956, 1028, 1064, 1092, 1116, 1140, 1164, 1188)
    for offset in offsets:
        opcode, value = struct.unpack_from('<Hh', data, pgen + offset)
        if opcode != 38:
            raise SystemExit("Unexpected SoundFont generator")
        struct.pack_into('<h', data, pgen + offset + 2, value - 2400)
    if sha256(data).hexdigest() != OUTPUT_HASH:
        raise SystemExit("The generated preview bank failed verification")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        scratch = Path(tmp) / target.name
        scratch.write_bytes(data)
        target.hardlink_to(scratch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing files from the upstream publishers")
    args = parser.parse_args()
    source_asset(MODEL, args.download)
    prepare_bank(source_asset(BANK, args.download))
    print("Verified RMVPE, GeneralUser GS and Melody GS.")
