"""Fetch the exact SemRayLoc modules used by the relocalizer."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REVISION = "072b7a3d6056c44ad95d08b269bdd296fc3eadab"
URL = f"https://raw.githubusercontent.com/TAU-VAILab/SemRayLoc/{REVISION}"
ROOT = Path(__file__).resolve().parent / "third_party/semrayloc"
FILES = {
    "evaluation/candidate_extractor.py": "d36812de1bc9eaeb818acc5ab11925794f4f014925d609c8629bb46bd8102abc",
    "evaluation/localization_helpers.py": "f80df748820074357b48cdd307980fe734a1f3f5cfd46703b7c40dcec67db8b1",
    "modules/semantic/semantic_mapper.py": "3f3351c7ca2cef32ee8e3a07eb6b63f2e3f4b10ca591ac024531224cbedb6a23",
    "utils/localization_utils.py": "5b72304f88c82785dde314ce301d5b78de33598acc7a38618db89b129a7284ce",
}


def main():
    for name, digest in FILES.items():
        path = ROOT / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(f"{URL}/{name}", timeout=30) as response:
            content = response.read()
        if sha256(content).hexdigest() != digest:
            raise RuntimeError(f"Unexpected SHA-256 for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print(f"SemRayLoc {REVISION} is ready at {ROOT}")


if __name__ == "__main__":
    main()
