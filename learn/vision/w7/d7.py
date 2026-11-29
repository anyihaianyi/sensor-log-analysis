from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
PHOTO = ROOT / "data/samples/my_photo.jpg"
MODEL = ROOT / "weights/yolo11n.pt"
OUT = ROOT / "figs/w7_d7_rewrite.jpg"

model = YOLO(MODEL)
r = model(PHOTO, device=0, verbose=False)[0]

im = Image.open(PHOTO).convert("RGB")
draw = ImageDraw.Draw(im)

line = max(3, im.width // 300)
font = ImageFont.load_default(line * 4)

for b in r.boxes:
    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
    
    label = f"name={r.names[int(b.cls[0])]} conf={float(b.conf[0]):.2f}"
    bb = draw.textbbox((0, 0), label, font = font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad = line // 2

    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=12)
    draw.rectangle([x1, y1, x1 + tw + 2 * pad, y1 + th + 2 * pad], fill=(255, 0, 0))    
    draw.text((x1 + pad - bb[0], y1 + pad - bb[1]), label, fill=(255, 255, 255), font=font)

    print(f"  {label:16s} xyxy=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")

im.save(OUT)
