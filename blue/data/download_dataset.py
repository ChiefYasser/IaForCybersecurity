import os
import urllib.error
import urllib.request

RAW_DIR = os.path.join("data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

MIRRORS = {
    "UNSW_NB15_training-set.csv": [
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv",
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv",
    ],
    "UNSW_NB15_testing-set.csv": [
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_testing-set.csv",
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv",
    ],
}


def download_from_url(url: str, dest: str) -> bool:
    tmp_path = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
            data = resp.read()
            out.write(data)

        if os.path.getsize(tmp_path) < 1_000_000:
            with open(tmp_path, "rb") as f:
                head = f.read(200).decode("utf-8", errors="ignore").lower()
            if "<html" in head or "<!doctype" in head or "not found" in head:
                os.remove(tmp_path)
                return False

        os.replace(tmp_path, dest)
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"    [WARN] Failed from {url}: {exc}")
        return False


def main():
    for filename, urls in MIRRORS.items():
        dest = os.path.join(RAW_DIR, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"[SKIP] {dest} already exists ({os.path.getsize(dest):,} bytes).")
            continue

        print(f"[DOWN] Fetching {filename}...")
        downloaded = False
        for url in urls:
            print(f"    Trying {url}")
            if download_from_url(url, dest):
                print(f"[OK] Saved to {dest} ({os.path.getsize(dest):,} bytes)")
                downloaded = True
                break

        if not downloaded:
            print(f"[ERR] Could not auto-download {filename}.")
            print(
                f"      Download UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv "
                f"manually (e.g. from Kaggle or UNSW Research) and place them in {RAW_DIR}\\"
            )


if __name__ == "__main__":
    main()