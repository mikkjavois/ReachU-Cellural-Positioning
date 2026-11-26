from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data-original.csv"
OUTPUT_FILE = BASE_DIR / "data-one-per-second.csv"


def main() -> None:
    data = pd.read_csv(INPUT_FILE)
    seconds = pd.to_datetime(data["timestamp"], utc=True).dt.floor("s")
    one_per_second = data.loc[~seconds.duplicated(keep="first")]
    one_per_second.to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote {len(one_per_second)} records to {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
