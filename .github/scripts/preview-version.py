"""Prints the version of the preview packages built from main.

Reads release tags (v<major>.<minor>.<patch>[-<prerelease>]) on stdin and takes the
highest one by SemVer precedence, whatever branch it was released from:

- before any release tag exists, previews use <default_version>-preview.<run number> (default 0.1.0);
- after a release like 0.1.0, previews are 0.1.1-preview.<run number>;
- after a prerelease like 0.2.0-beta.1, previews are 0.2.0-beta.1.preview.<run number>.

Previews always have a prerelease label, so they never collide with a release, and they
sort above the latest release or prerelease and below the next one. The run number keeps
them increasing.

    git ls-remote --tags --refs origin 'v*' | sed 's|.*refs/tags/||' | python3 preview-version.py <run number> [default_version]
"""

import re
import sys

TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")


def precedence(version):
    major, minor, patch, prerelease = version
    # A release sorts above its prereleases. Prerelease identifiers compare numerically
    # when they are numbers, below text identifiers, and a longer list wins on a tie.
    labels = [] if prerelease is None else [
        (0, int(p), "") if p.isdigit() else (1, 0, p) for p in prerelease.split(".")
    ]
    return (major, minor, patch, prerelease is None, labels)


def main():
    if len(sys.argv) not in (2, 3) or not sys.argv[1].isdigit():
        sys.exit("usage: preview-version.py <run number> [default_version] < tags")
    run = sys.argv[1]
    default_version = sys.argv[2] if len(sys.argv) == 3 else "0.1.0"

    versions = []
    for line in sys.stdin:
        match = TAG.match(line.strip())
        if match:
            major, minor, patch, prerelease = match.groups()
            versions.append((int(major), int(minor), int(patch), prerelease))

    if not versions:
        print(f"{default_version}-preview.{run}")
        return

    major, minor, patch, prerelease = max(versions, key=precedence)
    if prerelease is None:
        print(f"{major}.{minor}.{patch + 1}-preview.{run}")
    else:
        print(f"{major}.{minor}.{patch}-{prerelease}.preview.{run}")


if __name__ == "__main__":
    main()
