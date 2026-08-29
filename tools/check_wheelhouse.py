"""Does a candidate wheelhouse's lock file resolve against the wheels it ships?

Run: python tools/check_wheelhouse.py LOCK_FILE OWNER/SLUG

`install_vllm_wheelhouse` runs `pip install --no-index --find-links WHEELHOUSE
--requirement requirements.lock`. With `--no-index` there is no fallback: a pin
whose wheel is absent, or whose wheel is built for the wrong Python or platform,
fails the install and kills the run before a single game is played.

None of that needs a GPU to check. This reads the lock, lists the dataset, and
reports any pin that has no matching wheel -- so a wheelhouse swap can be
falsified for the price of a 4 KB download instead of 2.6 h of quota.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# PEP 427: {distribution}-{version}(-{build})?-{python}-{abi}-{platform}.whl
WHEEL = re.compile(r"^(?P<name>[^-]+)-(?P<ver>[^-]+)-.*\.whl$")
PIN = re.compile(r"^\s*(?P<name>[A-Za-z0-9._-]+)\s*==\s*(?P<ver>[^\s;#]+)")


def norm(name: str) -> str:
    """PEP 503 normalisation: wheels use _, requirements often use -."""
    return re.sub(r"[-_.]+", "-", name).lower()


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    lock_path, ref = Path(argv[1]), argv[2]

    pins: dict[str, str] = {}
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("#") or not line.strip():
            continue
        m = PIN.match(line)
        if m:
            pins[norm(m.group("name"))] = m.group("ver")
    print(f"lock: {len(pins)} pinned requirements")

    files: list[str] = []
    token = None
    for _ in range(10):
        cmd = ["kaggle", "datasets", "files", ref, "--page-size", "500"]
        if token:
            cmd += ["--page-token", token]
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
        page = [ln.split()[0] for ln in out.splitlines()
                if ln.strip() and not ln.startswith(("name", "---", "Next"))]
        files += [f for f in page if f.endswith(".whl")]
        m = re.search(r"Next Page Token = (\S+)", out)
        if not m:
            break
        token = m.group(1)
    print(f"dataset: {len(files)} wheels")

    have: dict[str, set] = {}
    py_tags: dict[str, str] = {}
    for f in files:
        m = WHEEL.match(f)
        if m:
            have.setdefault(norm(m.group("name")), set()).add(m.group("ver"))
            py_tags[norm(m.group("name"))] = f

    missing, wrong_version = [], []
    for name, ver in sorted(pins.items()):
        if name not in have:
            missing.append(f"{name}=={ver}")
        elif ver not in have[name]:
            wrong_version.append(f"{name}=={ver} (ships {sorted(have[name])})")

    print(f"\nmissing wheel entirely : {len(missing)}")
    for x in missing[:20]:
        print("   ", x)
    print(f"version mismatch       : {len(wrong_version)}")
    for x in wrong_version[:20]:
        print("   ", x)

    # Python/platform tags must match the Kaggle image (cp312, manylinux x86_64).
    bad_tag = [f for f in files
               if ("cp3" in f and "cp312" not in f and "abi3" not in f)
               or ("linux" not in f and "any" not in f)]
    print(f"\nwheels not cp312/abi3 or not linux : {len(bad_tag)}")
    for f in bad_tag[:10]:
        print("   ", f)

    for key in ("vllm", "torch", "flashinfer-python", "transformers"):
        if key in pins:
            print(f"  pinned {key:20} {pins[key]}")

    ok = not missing and not wrong_version and not bad_tag
    print("\n" + ("PASS - the lock resolves against the shipped wheels"
                  if ok else "FAIL - this wheelhouse would break the install"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
