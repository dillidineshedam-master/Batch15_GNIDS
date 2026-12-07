import os, ssl, urllib.request

ctx = ssl._create_unverified_context()
os.makedirs("data/raw", exist_ok=True)

mirrors = {
    "UNSW_NB15_training-set.csv": [
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv",
        "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/master/data/UNSW-NB15/UNSW_NB15_training-set.csv",
        "https://raw.githubusercontent.com/princee1/UNSW_NB15-Data-analysis/main/UNSW_NB15_training-set.csv",
        "https://huggingface.co/datasets/Mari4Z/unsw-nb15-dvc-storage/resolve/main/UNSW_NB15_training-set.csv",
    ],
    "UNSW_NB15_testing-set.csv": [
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv",
        "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/master/data/UNSW-NB15/UNSW_NB15_testing-set.csv",
        "https://raw.githubusercontent.com/princee1/UNSW_NB15-Data-analysis/main/UNSW_NB15_testing-set.csv",
        "https://huggingface.co/datasets/Mari4Z/unsw-nb15-dvc-storage/resolve/main/UNSW_NB15_testing-set.csv",
    ],
}

for fname, urls in mirrors.items():
    out = os.path.join("data", "raw", fname)
    ok = False
    for url in urls:
        try:
            print(f"Trying {fname} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
                data = r.read()
            if len(data) > 5_000_000 and b"dur" in data[:1000]:
                with open(out, "wb") as f:
                    f.write(data)
                print(f"  -> OK ({len(data)/(1024*1024):.2f} MB)")
                ok = True
                break
            else:
                print(f"  -> Skipped (size={len(data)} bytes)")
        except Exception as e:
            print(f"  -> Failed: {e}")
    if not ok:
        print(f"FAILED to fetch {fname}. Download manually from Kaggle (mrwellsdavid/unsw-nb15) into data/raw/")
