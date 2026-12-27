# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import json
import os
import shutil
import subprocess
import sys
import tarfile
import traceback
from io import BytesIO

from .lance import language_model_home

LANGUAGE_MODEL_HOME = language_model_home()


def _safe_tar_extractall(tar, dest_dir):
    """Extract tar safely, blocking path traversal attacks (CVE-2007-4559).

    On Python >= 3.12 uses the built-in ``filter="data"`` safeguard.
    On older versions, manually validates every member path.
    """
    if sys.version_info >= (3, 12):
        tar.extractall(path=dest_dir, filter="data")
    else:
        abs_dest = os.path.realpath(dest_dir)
        for member in tar.getmembers():
            member_path = os.path.join(dest_dir, member.name)
            abs_member = os.path.realpath(member_path)
            if not abs_member.startswith(abs_dest + os.sep) and abs_member != abs_dest:
                raise Exception(
                    f"Tar member '{member.name}' would extract outside target directory"
                )
        tar.extractall(path=dest_dir)


def check_lindera():
    if not shutil.which("lindera"):
        raise Exception(
            "lindera is not installed. Please install it by following https://github.com/lindera/lindera/tree/main/lindera-cli"
        )


def import_requests():
    try:
        import requests
    except Exception:
        raise Exception("requests is not installed, Please pip install requests")
    return requests


def download_jieba():
    dirname = os.path.join(LANGUAGE_MODEL_HOME, "jieba", "default")
    os.makedirs(dirname, exist_ok=True)
    try:
        requests = import_requests()
        resp = requests.get(
            "https://github.com/messense/jieba-rs/raw/refs/heads/main/jieba/src/data/dict.txt"
        )
        resp.raise_for_status()
        content = resp.content
        with open(os.path.join(dirname, "dict.txt"), "wb") as out:
            out.write(content)
    except Exception as _:
        traceback.print_exc()
        print(
            "Download jieba language model failed. Please download dict.txt from "
            "https://github.com/messense/jieba-rs/tree/main/jieba/src/data "
            f"and put it in {dirname}"
        )


# Lance reads dictionaries with the lindera crate pinned in Cargo.toml. A dictionary
# built by a different major version of lindera-cli has another on-disk format, and
# the build flags differ too, so the CLI and the metadata.json must match this version.
LINDERA_VERSION = "3.0.7"

# The source archives lindera <LINDERA_VERSION> builds from (lindera-<lm>/build.rs):
# their CSV files must be in the encoding that the metadata.json declares (UTF-8).
LINDERA_DICTIONARY_URLS = {
    "ipadic": "https://Lindera.dev/mecab-ipadic-2.7.0-20250920.tar.gz",
    "ko-dic": "https://Lindera.dev/mecab-ko-dic-2.1.1-20180720.tar.gz",
    "unidic": "https://Lindera.dev/unidic-mecab-2.1.2.tar.gz",
}


def check_lindera_version():
    output = subprocess.run(
        ["lindera", "--version"], capture_output=True, text=True, check=True
    ).stdout
    version = output.split()[-1] if output.split() else ""
    if version.split(".")[0] != LINDERA_VERSION.split(".")[0]:
        raise Exception(
            f"lindera-cli {version or '(unknown version)'} cannot build a dictionary "
            f"that Lance can read. Please install lindera-cli {LINDERA_VERSION}: "
            f"cargo install lindera-cli --version {LINDERA_VERSION} --locked"
        )


def download_lindera(lm: str):
    if lm not in LINDERA_DICTIONARY_URLS:
        raise Exception(f"language model {lm} is not supported")
    check_lindera()
    check_lindera_version()
    requests = import_requests()
    dirname = os.path.join(LANGUAGE_MODEL_HOME, "lindera", lm)
    src_dirname = os.path.join(dirname, "src")
    main_dirname = os.path.join(dirname, "main")
    metadata_path = os.path.join(dirname, "metadata.json")
    url = LINDERA_DICTIONARY_URLS[lm]
    os.makedirs(src_dirname, exist_ok=True)

    metadata_url = (
        "https://raw.githubusercontent.com/lindera/lindera/"
        f"v{LINDERA_VERSION}/lindera-{lm}/metadata.json"
    )
    print(f"downloading dictionary metadata: {metadata_url}")
    resp = requests.get(metadata_url)
    resp.raise_for_status()
    with open(metadata_path, "wb") as out:
        out.write(resp.content)

    print(f"downloading language model: {url}")
    resp = requests.get(url)
    resp.raise_for_status()
    print(f"unzip language model: {url}")
    with tarfile.open(fileobj=BytesIO(resp.content)) as tar:
        _safe_tar_extractall(tar, src_dirname)
        name = tar.getnames()[0]

    cmd = [
        "lindera",
        "build",
        "--src",
        os.path.join(src_dirname, name),
        "--dest",
        main_dirname,
        "--metadata",
        metadata_path,
    ]
    print(f"compiling language model: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    # `base_tokenizer="lindera/<lm>"` loads <lm>/config.yml; keep one the user wrote.
    config_path = os.path.join(dirname, "config.yml")
    if not os.path.exists(config_path):
        with open(config_path, "w") as out:
            # A JSON string is a valid YAML double-quoted scalar, with the
            # backslashes of a Windows path and any quote escaped.
            out.write(
                "segmenter:\n"
                '  mode: "normal"\n'
                f"  dictionary: {json.dumps(main_dirname, ensure_ascii=False)}\n"
            )
    print(f"language model is ready: lindera/{lm}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Lance tokenizer language model downloader"
    )
    parser.add_argument("tokenizer", choices=["jieba", "lindera"])
    parser.add_argument("-l", "--languagemodel")
    args = parser.parse_args()
    print(f"LANCE_LANGUAGE_MODEL_HOME={LANGUAGE_MODEL_HOME}")
    if args.tokenizer == "jieba":
        download_jieba()
    elif args.tokenizer == "lindera":
        download_lindera(args.languagemodel)


if __name__ == "__main__":
    main()
