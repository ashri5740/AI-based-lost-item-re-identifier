# generate_dummy_images.py
from PIL import Image, ImageDraw
import os

os.makedirs("dataset/images", exist_ok=True)

for i in range(1, 6):  # 5 dummy images
    img = Image.new('RGB', (224, 224), color=(i*40, i*50, i*60))
    d = ImageDraw.Draw(img)
    d.text((10,10), f"Item {i}", fill=(255,255,255))
    img.save(f"dataset/images/item_{i}.jpg")

print("✅ Dummy images created")
