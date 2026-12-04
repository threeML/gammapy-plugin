import argparse
import logging
import pathlib
import re
import subprocess

from packaging.version import Version

log = logging.getLogger(__name__)
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RELEASE_HEADING = re.compile(r"^## \[v?(\d+\.\d+(?:\.\d+)?)\]")


def get_next_version():
    latest_v = Version(
        subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0"], cwd=REPO_ROOT
        )
        .decode("utf8")
        .strip("\n")
    )
    if not latest_v.is_prerelease:
        raise ValueError(
            "Latest tag is not a prerelease - please manually specify next version"
        )

    return f"v{latest_v.major}.{latest_v.minor}.{latest_v.micro}"


def generate_base_changelog(future_release, output_path):

    subprocess.run(
        [
            "github_changelog_generator",
            "-u",
            "threeML",
            "-p",
            "gammapy-plugin",
            "--exclude-tags-regex",
            "(.+)(dev)([0-9]?)",
            "--future-release",
            future_release,
            "-o",
            output_path,
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    log.info("Successfully created changelog")


def reformat_base_changelog(file):
    with open(file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    full_text = []
    current_release = None
    for li in lines:
        match = RELEASE_HEADING.match(li)
        if match:
            version = Version(match.group(1))
            li = "#" + li
            release = (version.major, version.minor)
            if current_release != release:
                full_text.append(f"\n## v{version.major}.{version.minor}\n")
                current_release = release
            full_text.append(li)
        else:
            full_text.append(li)

    with open(file, "w", encoding="utf-8") as f:
        f.writelines(full_text)
    log.info("Successfully reformatted changelog")


def main(argv=None):
    parser = argparse.ArgumentParser(
        add_help=True,
        epilog=(
            "Please check out "
            "https://github.com/github-changelog-generator/github-changelog-generator"
            " beforehand - especially the part about token authentication"
        ),
    )
    parser.add_argument(
        "-f",
        "--future_version",
        help="Specify the version of the next release, e.g. v2.5.2",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    if args.future_version is None:
        args.future_version = get_next_version()

    output_path = pathlib.Path(__file__).resolve().parent / "CHANGELOG.md"
    generate_base_changelog(args.future_version, output_path)
    reformat_base_changelog(output_path)
    destination = REPO_ROOT / "CHANGELOG.md"
    output_path.replace(destination)
    log.info("Moved changelog to %s", destination)


if __name__ == "__main__":
    main()
