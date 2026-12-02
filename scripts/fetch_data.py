from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
WORKBOOK_PATH = RAW_DATA_DIR / "online_retail_II.xlsx"
UCI_ARCHIVE_URL = (
    "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
)
EXPECTED_WORKBOOK = "online_retail_II.xlsx"


def fetch_workbook(force: bool = False) -> Path:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if WORKBOOK_PATH.is_file() and not force:
        print(f"Dataset already exists: {WORKBOOK_PATH}")
        return WORKBOOK_PATH

    with tempfile.TemporaryDirectory(
        prefix=".uci-online-retail-ii-", dir=RAW_DATA_DIR
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        archive_path = temporary_path / "online-retail-ii.zip"
        workbook_path = temporary_path / EXPECTED_WORKBOOK
        request = Request(
            UCI_ARCHIVE_URL,
            headers={"User-Agent": "RetailSignalDashboard/1.0"},
        )
        print(f"Downloading UCI Online Retail II from {UCI_ARCHIVE_URL}")
        with urlopen(request, timeout=120) as response:
            with archive_path.open("wb") as archive_file:
                shutil.copyfileobj(response, archive_file, length=1024 * 1024)

        try:
            archive = zipfile.ZipFile(archive_path)
        except zipfile.BadZipFile as exc:
            raise RuntimeError("The UCI download was not a valid ZIP archive.") from exc

        with archive:
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise RuntimeError(
                    f"The UCI archive contains a corrupt member: {corrupt_member}"
                )
            workbook_members = [
                member
                for member in archive.namelist()
                if Path(member).name.casefold() == EXPECTED_WORKBOOK.casefold()
            ]
            if len(workbook_members) != 1:
                raise RuntimeError(
                    "Expected one online_retail_II.xlsx workbook in the UCI "
                    f"archive; found {len(workbook_members)}."
                )
            with archive.open(workbook_members[0]) as source:
                with workbook_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)

        if workbook_path.stat().st_size == 0:
            raise RuntimeError("The downloaded UCI workbook is empty.")
        WORKBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
        workbook_path.replace(WORKBOOK_PATH)

    print(f"Dataset saved to: {WORKBOOK_PATH}")
    print(f"Workbook size: {WORKBOOK_PATH.stat().st_size / (1024 * 1024):.1f} MiB")
    return WORKBOOK_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch the public UCI Online Retail II workbook."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the existing local workbook with a fresh download.",
    )
    arguments = parser.parse_args()
    fetch_workbook(force=arguments.force)


if __name__ == "__main__":
    main()
