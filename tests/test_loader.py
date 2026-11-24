import pytest

from simple_rag.loader import load_directory
from simple_rag.models import LoaderError


def test_document_has_text_and_source(tmp_path):
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")

    [doc] = load_directory(tmp_path)

    assert doc.text == "hello"
    assert doc.metadata["source"] == str(tmp_path / "notes.txt")


def test_loads_txt_and_md_recursively_in_path_order(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.txt").write_text("c", encoding="utf-8")
    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")

    docs = load_directory(tmp_path)

    assert [d.metadata["source"] for d in docs] == [
        str(tmp_path / "a.txt"),
        str(tmp_path / "b.md"),
        str(tmp_path / "sub" / "c.txt"),
    ]
    assert [d.text for d in docs] == ["a", "b", "c"]


def test_reads_files_as_utf8(tmp_path):
    (tmp_path / "pl.txt").write_text("zażółć gęślą jaźń", encoding="utf-8")

    [doc] = load_directory(tmp_path)

    assert doc.text == "zażółć gęślą jaźń"


def test_unsupported_files_are_ignored(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n")

    docs = load_directory(tmp_path)

    assert [d.metadata["source"] for d in docs] == [str(tmp_path / "a.txt")]


def test_empty_and_whitespace_files_are_skipped(tmp_path):
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "blank.md").write_text("  \n\t", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")

    docs = load_directory(tmp_path)

    assert [d.metadata["source"] for d in docs] == [str(tmp_path / "a.txt")]


def test_missing_directory_raises_loader_error_naming_path(tmp_path):
    missing = tmp_path / "nope"

    with pytest.raises(LoaderError, match="nope"):
        load_directory(missing)


def test_file_path_raises_loader_error(tmp_path):
    file = tmp_path / "a.txt"
    file.write_text("a", encoding="utf-8")

    with pytest.raises(LoaderError, match="not a directory"):
        load_directory(file)
