"""Download selected scenes of the public linear AirSAS dataset into data/airsas/.

Dataset: Blanford et al., "An in-air synthetic aperture sonar dataset of target scattering in
environments of varying complexity," Scientific Data 11, 1196 (2024); data on figshare
(https://doi.org/10.6084/m9.figshare.26961892, CC BY), code at github.com/tblanford/airsas.

The scenes come as one 92 GB zip. This script reads the zip's index over HTTP and extracts only the
files you ask for (about 178 MB per scene), so nothing else is downloaded.

File names: tXeY_NN.h5 with target t0 none, t1 solid sphere, t2 hollow sphere, t3 letter O, t4 letter Q;
background e1 free field, e2 flat interface, e3 rough interface (proud), e4 partially buried.

    python scripts/get_airsas.py --list                          # what is available, with sizes
    python scripts/get_airsas.py                                 # default starter set (~1.3 GB)
    python scripts/get_airsas.py --prefix t1e1 t2e1 --count 10   # 10 solid + 10 hollow, free field
"""

from __future__ import annotations

import argparse
import collections
import os
import urllib.request

try:
    from remotezip import RemoteZip
except ImportError:  # pragma: no cover
    raise SystemExit("needs the remotezip package: pip install remotezip")

SCENES_URL = "https://ndownloader.figshare.com/files/49062316"           # scenes.zip (92 GB)
CHARACTERIZATION_URL = "https://ndownloader.figshare.com/files/49061617"  # characterization data.zip


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(root, "data", "airsas"))
    p.add_argument("--prefix", nargs="+", default=["t1e1", "t2e1", "t0e1"],
                   help="scene prefixes to fetch (default: solid sphere, hollow sphere, empty; free field)")
    p.add_argument("--count", type=int, default=3, help="collections per prefix")
    p.add_argument("--list", action="store_true", help="list available files and sizes, download nothing")
    args = p.parse_args()

    with RemoteZip(SCENES_URL) as z:
        infos = [i for i in z.infolist() if i.filename.endswith(".h5")]
        if args.list:
            groups = collections.defaultdict(list)
            for i in infos:
                groups[os.path.basename(i.filename).split("_")[0]].append(i.file_size)
            for k in sorted(groups):
                print(f"{k:<6} {len(groups[k]):>3} files  {sum(groups[k]) / 1e9:6.1f} GB")
            print(f"total  {len(infos):>3} files  {sum(i.file_size for i in infos) / 1e9:6.1f} GB")
            return
        want = []
        for pre in args.prefix:
            match = sorted((i for i in infos if os.path.basename(i.filename).startswith(pre + "_")), key=lambda i: i.filename)
            if not match:
                print(f"no files start with {pre}_ (try --list)")
            want += match[: args.count]
        os.makedirs(args.out, exist_ok=True)
        print(f"fetching {len(want)} scene files ({sum(i.file_size for i in want) / 1e9:.1f} GB) into {args.out}")
        for i in want:
            dest = os.path.join(args.out, i.filename)
            if os.path.exists(dest) and os.path.getsize(dest) == i.file_size:
                print("  have", i.filename)
                continue
            print("  get ", i.filename, f"({i.file_size / 1e6:.0f} MB)")
            z.extract(i, args.out)

    char_zip = os.path.join(args.out, "characterization_data.zip")
    if not os.path.exists(char_zip):
        print("  get  characterization data (calibration, sensor coordinates, target notes)")
        urllib.request.urlretrieve(CHARACTERIZATION_URL, char_zip)
    print("done. Files are in", os.path.join(args.out, "scenes"))


if __name__ == "__main__":
    main()
