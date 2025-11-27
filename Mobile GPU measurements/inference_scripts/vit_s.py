import os
import torch
from PIL import Image
import random
from transformers import AutoImageProcessor, AutoModelForImageClassification


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"The script is running on {device}")

processor = AutoImageProcessor.from_pretrained("WinKawaks/vit-small-patch16-224")
model = AutoModelForImageClassification.from_pretrained("WinKawaks/vit-small-patch16-224")
model.to(device)
model.eval()

test_dir = "sampled_images"
image_files = [os.path.join(test_dir, f) for f in os.listdir(test_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if len(image_files) < 1000:
    raise ValueError(f"Found only {len(image_files)} images in {test_dir}, but 1000 are required.")

sampled_files = random.sample(image_files, 1000)

predictions = {}
for img_path in sampled_files:
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception as e:
        print(f"Skipping {img_path} due to error: {e}")
        continue

    inputs = processor(images=img, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_idx = logits.argmax(-1).item()
    predictions[img_path] = predicted_idx

with open("output_vit_s.csv", "w") as f:
    for img_path, pred in predictions.items():
        f.write(f"{img_path},{pred}\n")
print(f"vit_s: Saved predictions for {len(predictions)} images to {{output_vit_small.csv}}")