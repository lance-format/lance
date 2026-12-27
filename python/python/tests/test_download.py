# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import io
import subprocess
import sys
import tarfile
import types

import pytest
from lance import download


def _dictionary_tarball():
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        info = tarfile.TarInfo("mecab-ko-dic-2.1.1-20180720")
        info.type = tarfile.DIRTYPE
        tar.addfile(info)
    return data.getvalue()


class _Response:
    def __init__(self, content, status=200):
        self.content = content
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")


@pytest.fixture()
def fake_lindera(tmp_path, monkeypatch):
    """Stand in for the network and lindera-cli, and record what was run."""
    calls = {"commands": [], "urls": [], "version": "lindera 3.0.7\n"}
    responses = {}

    def get(url):
        calls["urls"].append(url)
        if url in responses:
            return responses[url]
        if url.endswith("metadata.json"):
            return _Response(b'{"name": "ko-dic"}')
        return _Response(_dictionary_tarball())

    def run(cmd, **kwargs):
        calls["commands"].append((cmd, kwargs))
        if cmd[1:] == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=calls["version"])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=get))
    monkeypatch.setattr(download.subprocess, "run", run)
    monkeypatch.setattr(download.shutil, "which", lambda _: "/usr/bin/lindera")
    monkeypatch.setattr(download, "LANGUAGE_MODEL_HOME", str(tmp_path))
    calls["responses"] = responses
    return calls


def test_download_lindera_ko_dic_builds_with_current_cli_flags(tmp_path, fake_lindera):
    download.download_lindera("ko-dic")

    model_dir = tmp_path / "lindera" / "ko-dic"
    build_cmd, build_kwargs = fake_lindera["commands"][-1]
    assert build_cmd == [
        "lindera",
        "build",
        "--src",
        str(model_dir / "src" / "mecab-ko-dic-2.1.1-20180720"),
        "--dest",
        str(model_dir / "main"),
        "--metadata",
        str(model_dir / "metadata.json"),
    ]
    assert build_kwargs.get("check") is True
    assert fake_lindera["urls"][0] == (
        "https://raw.githubusercontent.com/lindera/lindera/"
        f"v{download.LINDERA_VERSION}/lindera-ko-dic/metadata.json"
    )
    assert (model_dir / "metadata.json").read_bytes() == b'{"name": "ko-dic"}'
    # base_tokenizer="lindera/ko-dic" reads this file to find the built dictionary.
    assert (
        f'dictionary: "{model_dir / "main"}"' in (model_dir / "config.yml").read_text()
    )


def test_download_lindera_keeps_existing_config(tmp_path, fake_lindera):
    model_dir = tmp_path / "lindera" / "ko-dic"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yml").write_text("segmenter:\n  mode: decompose\n")

    download.download_lindera("ko-dic")

    assert (model_dir / "config.yml").read_text() == ("segmenter:\n  mode: decompose\n")


def test_download_lindera_rejects_other_cli_major_version(fake_lindera):
    fake_lindera["version"] = "lindera 7.1.0\n"

    with pytest.raises(Exception, match="cargo install lindera-cli --version"):
        download.download_lindera("ko-dic")
    assert fake_lindera["urls"] == []


def test_download_lindera_fails_on_http_error(tmp_path, fake_lindera):
    url = download.LINDERA_DICTIONARY_URLS["ko-dic"]
    fake_lindera["responses"][url] = _Response(b"not found", status=404)

    with pytest.raises(RuntimeError, match="HTTP 404"):
        download.download_lindera("ko-dic")
    assert not (tmp_path / "lindera" / "ko-dic" / "config.yml").exists()


def test_download_lindera_fails_when_build_fails(tmp_path, fake_lindera, monkeypatch):
    def run(cmd, **kwargs):
        if cmd[1:] == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="lindera 3.0.7\n")
        raise subprocess.CalledProcessError(2, cmd)

    monkeypatch.setattr(download.subprocess, "run", run)

    with pytest.raises(subprocess.CalledProcessError):
        download.download_lindera("ko-dic")
    assert not (tmp_path / "lindera" / "ko-dic" / "config.yml").exists()


def test_download_jieba_keeps_dict_on_http_error(tmp_path, fake_lindera, capsys):
    dict_path = tmp_path / "jieba" / "default" / "dict.txt"
    dict_path.parent.mkdir(parents=True)
    dict_path.write_bytes(b"good dictionary")
    url = (
        "https://github.com/messense/jieba-rs/raw/refs/heads/main/jieba/src/data/"
        "dict.txt"
    )
    fake_lindera["responses"][url] = _Response(b"not found", status=404)

    download.download_jieba()

    assert dict_path.read_bytes() == b"good dictionary"
    assert "Download jieba language model failed" in capsys.readouterr().out


def test_download_lindera_rejects_unknown_model(fake_lindera):
    with pytest.raises(Exception, match="not supported"):
        download.download_lindera("cc-cedict")
    assert fake_lindera["commands"] == []


def test_download_lindera_config_quotes_any_model_home(
    tmp_path, fake_lindera, monkeypatch
):
    # A Windows home ("C:\Users\...") or a quote in the path must not break the YAML.
    yaml = pytest.importorskip("yaml")
    home = tmp_path / 'C:\\Users\\Alice "lance"'
    monkeypatch.setattr(download, "LANGUAGE_MODEL_HOME", str(home))

    download.download_lindera("ko-dic")

    model_dir = home / "lindera" / "ko-dic"
    config = yaml.safe_load((model_dir / "config.yml").read_text())
    assert config["segmenter"]["dictionary"] == str(model_dir / "main")


def test_lindera_ipadic_source_is_the_utf8_archive():
    # lindera 3 metadata declares UTF-8; the 2007 IPADIC archive is EUC-JP.
    assert download.LINDERA_DICTIONARY_URLS["ipadic"].endswith(
        "mecab-ipadic-2.7.0-20250920.tar.gz"
    )
