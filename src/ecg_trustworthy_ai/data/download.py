from pathlib import Path
import subprocess


def download_ptbxl(destination: Path, release: str = "1.0.3") -> None:
    raise NotImplementedError(
        "Use the explicit --execute CLI only after checking available disk and terms"
    )
    destination.mkdir(parents=True, exist_ok=True)
    url = f"https://physionet.org/files/ptb-xl/{release}/"
    command = [
        "wget",
        "-r",
        "-N",
        "-c",
        "-np",
        "-nH",
        "--cut-dirs=3",
        "-P",
        str(destination),
        url,
    ]
    subprocess.run(command, check=True)
