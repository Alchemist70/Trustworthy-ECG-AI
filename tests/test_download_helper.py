from scripts.download_ptbxl import parse_sha256sums


def test_parse_sha256sums_normalizes_relative_names(tmp_path) -> None:
    checksum_file = tmp_path / "SHA256SUMS.txt"
    checksum_file.write_text(
        ("A" * 64) + "  ./ptbxl_database.csv\n"
        + ("B" * 64) + "  records100/00000/00001_lr.dat\n",
        encoding="utf-8",
    )
    checksums = parse_sha256sums(checksum_file)
    assert checksums["ptbxl_database.csv"] == "a" * 64
    assert checksums["records100/00000/00001_lr.dat"] == "b" * 64
