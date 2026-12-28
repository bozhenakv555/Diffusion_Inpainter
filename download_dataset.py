import os
from datasets import load_dataset

#kam sa maju obrazky ulozit
train_dir = "D:/diffusion_inpainting/data/trainPlaces365"
val_dir = "D:/diffusion_inpainting/data/valPlaces365"
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

print("Stahujem Places365-Validation z Hugging Face...")
#stiahne dataset (na stranke je split pomenovany ako "train")
ds = load_dataset("dpdl-benchmark/Places365-Validation", split="train")
ds = ds.shuffle(seed=42)

#kolko obrazkov chceme ulozit na zaciatok (napr. 10000 pre rychly start, alebo len(ds) pre vsetkych 36500)
max_images = 10000 
val_count = int(max_images * 0.1) #10 % do val, 90 % do train

saved = 0
for item in ds:
    if saved >= max_images:
        break
        
    img = item["image"].convert("RGB") #vzdy RGB (3 kanaly)
    
    #preskocime priliz male obrazky (mensie ako 128x128)
    if img.width < 128 or img.height < 128:
        continue
        
    target_dir = val_dir if saved < val_count else train_dir
    img.save(os.path.join(target_dir, f"img_{saved:05d}.jpg"), quality=95)
    saved += 1
    
    if saved % 500 == 0:
        print(f"Ulozenych {saved}/{max_images} obrazkov...")

print(f"Hotovo! Ulozenych {saved} obrazkov do {train_dir} a {val_dir}.")