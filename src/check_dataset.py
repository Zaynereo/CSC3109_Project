from pathlib import Path
from PIL import Image

CLASSES = ["baseball_field", "basketball_court", "football_field", "tennis_court"]

for split in ["train", "val"]:
    root = Path("data") / split
    print(f"\n{split.upper()}")
    for cls in sorted([p for p in root.iterdir() if p.is_dir()]):
        imgs = list(cls.glob("*.jpg")) + list(cls.glob("*.png"))
        if imgs:
            sample = Image.open(imgs[0])
            print(f"  {cls.name}: {len(imgs)} images | size: {sample.size} | mode: {sample.mode}")
        else:
            print(f"  {cls.name}: 0 images")

print("\nExpected: 700 per class in train, 100 per class in val.")
