"""The reference-system fixes of PR0 (docs/plans/transcriptome-atlas.md §5):
what a proteome- or cDNA-only install does to the organism's pointers, and
the commands that assumed every install had a genome."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from constellation.cli.__main__ import main
from constellation.sequencing.reference.handle import (
    ReferenceNotInstalledError,
    read_defaults,
    read_meta_toml,
    resolve,
)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "refs"
    root.mkdir()
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(root))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return root


def _fasta(path: Path, records: dict[str, str]) -> Path:
    path.write_text("".join(f">{k}\n{v}\n" for k, v in records.items()))
    return path


def _proteins(tmp_path: Path) -> Path:
    return _fasta(tmp_path / "proteins.faa", {"p1": "MKTAYIAKQR", "p2": "MSEQNNTEMT"})


def _genome(tmp_path: Path) -> Path:
    return _fasta(tmp_path / "genome.fa", {"chr1": "ACGT" * 50})


def test_not_installed_prints_as_its_message_not_a_quoted_repr():
    exc = ReferenceNotInstalledError("no install of mouse\n  did you mean: mus_musculus?")
    assert str(exc) == "no install of mouse\n  did you mean: mus_musculus?"
    assert isinstance(exc, KeyError)


def test_a_proteome_imports_without_a_genome_and_says_what_it_holds(cache, tmp_path):
    prot = _proteins(tmp_path)
    rc = main(
        ["reference", "import", "--protein", str(prot), "--to-cache",
         "--handle", "denovo_mouse@local_import-20261201"]
    )
    assert rc == 0
    rel = cache / "denovo_mouse" / "local_import-20261201"
    assert (rel / "protein.faa").read_text() == prot.read_text()
    assert not (rel / "genome").exists()
    meta = read_meta_toml(rel)
    assert meta["contents"] == {
        "has_genome": False,
        "has_annotation": False,
        "has_proteome": True,
        "has_cdna": False,
    }
    assert meta["sha256"]["stored_protein_faa"] == hashlib.sha256(prot.read_bytes()).hexdigest()


def test_a_genome_without_gff_does_not_claim_an_annotation(cache, tmp_path):
    rc = main(
        ["reference", "import", "--fasta", str(_genome(tmp_path)), "--to-cache",
         "--handle", "yeast_local@local_import-20261201"]
    )
    assert rc == 0
    meta = read_meta_toml(cache / "yeast_local" / "local_import-20261201")
    assert meta["contents"]["has_genome"] is True
    assert meta["contents"]["has_annotation"] is False


def test_a_gzipped_fasta_is_stored_uncompressed(cache, tmp_path):
    plain = _proteins(tmp_path)
    gz = tmp_path / "proteins.faa.gz"
    gz.write_bytes(gzip.compress(plain.read_bytes()))
    rc = main(
        ["reference", "import", "--protein", str(gz), "--to-cache",
         "--handle", "gz_test@local_import-20261201"]
    )
    assert rc == 0
    assert (cache / "gz_test" / "local_import-20261201" / "protein.faa").read_text() == plain.read_text()


def test_the_handle_form_the_help_documents_is_the_one_accepted(cache, tmp_path, capsys):
    rc = main(
        ["reference", "import", "--protein", str(_proteins(tmp_path)), "--to-cache",
         "--handle", "x@local-20261201"]
    )
    assert rc == 2
    assert "--handle 'x@local-20261201'" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["reference", "import", "--help"])
    assert "local_import-<YYYYMMDD>" in capsys.readouterr().out


def test_a_proteome_only_install_never_takes_current_from_a_genome(cache, tmp_path):
    prot, genome = _proteins(tmp_path), _genome(tmp_path)

    def imp(*args: str) -> None:
        assert main(["reference", "import", *args, "--to-cache"]) == 0

    # First install, a proteome only: it is all there is, so it is current
    # and the default.
    imp("--protein", str(prot), "--handle", "org@local_import-20261201")
    assert read_defaults()["org"] == "local_import-20261201"
    # A genome arrives: it takes current, and the default from a release
    # with no genome (what every bare-handle consumer but one needs).
    imp("--fasta", str(genome), "--handle", "org@local_import-20261202")
    assert resolve("org").name == "local_import-20261202"
    assert read_defaults()["org"] == "local_import-20261202"
    # A later proteome-only install moves neither.
    imp("--protein", str(prot), "--handle", "org@local_import-20261203")
    assert resolve("org").name == "local_import-20261202"
    assert read_defaults()["org"] == "local_import-20261202"
    current = (cache / "org" / "current")
    assert (current.resolve() if current.is_symlink() else cache / "org" / (cache / "org" / "current.txt").read_text().strip()).name == "local_import-20261202"


def test_summary_and_validate_handle_a_proteome_only_install(cache, tmp_path, capsys):
    prot = _proteins(tmp_path)
    assert main(["reference", "import", "--protein", str(prot), "--to-cache",
                 "--handle", "org@local_import-20261201"]) == 0
    capsys.readouterr()
    assert main(["reference", "summary", "org@local_import-20261201"]) == 0
    out = capsys.readouterr().out
    assert "GenomeReference: (none" in out
    assert "protein.faa: 2 proteins" in out

    assert main(["reference", "validate", "org@local_import-20261201"]) == 0
    assert "sha256 ok" in capsys.readouterr().out

    stored = cache / "org" / "local_import-20261201" / "protein.faa"
    stored.write_text(stored.read_text() + ">p3\nMMM\n")
    assert main(["reference", "validate", "org@local_import-20261201"]) == 1
    assert "sha256 differs" in capsys.readouterr().err


def test_link_links_whatever_the_install_holds(cache, tmp_path):
    assert main(["reference", "import", "--protein", str(_proteins(tmp_path)), "--to-cache",
                 "--handle", "org@local_import-20261201"]) == 0
    into = tmp_path / "analysis"
    assert main(["reference", "link", "org@local_import-20261201", "--into", str(into)]) == 0
    assert (into / "protein.faa").is_symlink()
    assert not (into / "genome").exists()


def test_fetch_failures_are_messages_not_tracebacks(cache, monkeypatch, capsys):
    def refuse(*_a, **_k):
        raise ReferenceNotInstalledError("no catalog row for 'not a species'\n  run `catalog update`")

    monkeypatch.setattr("constellation.sequencing.reference.fetch.fetch_reference", refuse)
    assert main(["reference", "fetch", "not a species"]) == 1
    err = capsys.readouterr().err
    assert "error: reference fetch 'not a species': no catalog row" in err
    assert "\\n" not in err


# ── Codex's review of PR0 (2026-12-01) ────────────────────────────────


def _genome_and_proteome(cache: Path, tmp_path: Path, handle: str) -> Path:
    assert main(
        ["reference", "import", "--fasta", str(_genome(tmp_path)), "--protein",
         str(_proteins(tmp_path)), "--to-cache", "--handle", handle]
    ) == 0
    organism, slug = handle.split("@")
    return cache / organism / slug


@pytest.mark.parametrize("damage", ["protein.faa", "genome/contigs.parquet"])
def test_validate_fails_when_a_declared_part_is_missing(cache, tmp_path, capsys, damage):
    rel = _genome_and_proteome(cache, tmp_path, "org@local_import-20261201")
    (rel / damage).unlink()
    capsys.readouterr()
    assert main(["reference", "validate", "org@local_import-20261201"]) == 1
    err = capsys.readouterr().err
    assert "FAILED" in err
    assert "validation passed" not in err


def test_validate_fails_when_an_undeclared_part_is_present(cache, tmp_path, capsys):
    assert main(["reference", "import", "--protein", str(_proteins(tmp_path)), "--to-cache",
                 "--handle", "org@local_import-20261201"]) == 0
    _fasta(cache / "org" / "local_import-20261201" / "cdna.fna", {"t1": "ACGT"})
    capsys.readouterr()
    assert main(["reference", "validate", "org@local_import-20261201"]) == 1
    assert "has_cdna = false" in capsys.readouterr().err


def test_an_intentionally_absent_part_is_not_a_failure(cache, tmp_path, capsys):
    assert main(["reference", "import", "--protein", str(_proteins(tmp_path)), "--to-cache",
                 "--handle", "org@local_import-20261201"]) == 0
    capsys.readouterr()
    assert main(["reference", "validate", "org@local_import-20261201"]) == 0
    out = capsys.readouterr().out
    assert "genome: not part of this install" in out
    assert "cdna: not part of this install" in out


def test_summary_reports_a_damaged_install(cache, tmp_path, capsys):
    rel = _genome_and_proteome(cache, tmp_path, "org@local_import-20261201")
    (rel / "protein.faa").unlink()
    capsys.readouterr()
    assert main(["reference", "summary", "org@local_import-20261201"]) == 1
    assert "protein.faa: DAMAGED" in capsys.readouterr().out


@pytest.mark.parametrize(
    "content", ["", ">p1\n>p2\n", "not a fasta file\n"], ids=["empty", "headers-only", "not-fasta"]
)
def test_an_unusable_protein_fasta_installs_nothing(cache, tmp_path, capsys, content):
    bad = tmp_path / "bad.faa"
    bad.write_text(content)
    assert main(["reference", "import", "--protein", str(bad), "--to-cache",
                 "--handle", "org@local_import-20261201"]) == 2
    assert "nothing was installed" in capsys.readouterr().err
    assert not (cache / "org" / "local_import-20261201").exists()
    assert "org" not in read_defaults()
    # The corrected retry is not refused as an existing install.
    assert main(["reference", "import", "--protein", str(_proteins(tmp_path)), "--to-cache",
                 "--handle", "org@local_import-20261201"]) == 0


def test_an_empty_genome_fasta_installs_nothing(cache, tmp_path, capsys):
    empty = tmp_path / "empty.fa"
    empty.write_text("")
    assert main(["reference", "import", "--fasta", str(empty), "--to-cache",
                 "--handle", "org@local_import-20261201"]) == 2
    assert not (cache / "org" / "local_import-20261201").exists()
