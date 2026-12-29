import random
from pathlib import Path
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

def generate_brush_mask(h: int = 128, w: int = 128):
    mask_img = Image.new("L", (w, h), 0)  #grayscale (L) img with height h & width w, filled with black(0)
    draw = ImageDraw.Draw(mask_img) #drawing tool (brush/pen) attached to mask_img so draw.line/ellipse modifies it directly

    strokes_num = random.randint(1, 8) 

    for brush_stroke in range(strokes_num): #spravime 1-8 tahov pre masku
        brush_width = random.randint(20, 35) #hrubsi stetec (namiesto 10, 20)
        pINstr_num = random.randint(40, 120) #dlhsie tahy (namiesto 3, 90)
        #pick a starting point - px somewhere inside the img (step from the border = 10% of pixels):
        x = random.randint(int(0.1 * w), int(0.9 * w))
        y = random.randint(int(0.1 * h), int(0.9 * h))
        for p in range(pINstr_num):
           x_smer = random.choice([-1, 0, 1]) #horizontal direction: left or right or staying the same
           y_smer = random.choice([-1, 0, 1]) #vertical direction: up or down or none
           radius = brush_width//2
           bounding_box=[(x-radius,y-radius),(x+radius,y+radius)] #circumscribed square - given by the top-left (x-r, y-r) and bottom-right (x+r, y+r) corners of the circle's (center: (x,y)) frame
           draw.ellipse(bounding_box, fill=255) #draw a white circle - one point p in a stroke
           x = max(0, min(w - 1, x + x_smer))
           y = max(0, min(h - 1, y + y_smer))

    mask_tensor = TF.to_tensor(mask_img) #converts img (0...255) to tensor in the form [1, h, w] where 1 stads for grayscale(1channel) (0.0...1.0)
    return mask_tensor

class InpaintingDataset(Dataset): #inherits from imported pytorch Dataset class
    def __init__(self, image_dir: str, patch_size: int = 128): #constructor
        super().__init__()  #calls parent pytorch Dataset constructor 
        self.patch_size = patch_size #size of square crop [H, W] (128x128 px) - full-res images would overflow GPU VRAM, and random crops give many training examples from one photo

        valid_formats = {".jpg", ".jpeg", ".png", ".webp"}     
        self.image_paths = []
        for p in Path(image_dir).rglob("*"):  #we'll check the whole directory (subdirectories included) to find paths to imgs
            if p.suffix.lower() in valid_formats:   
                self.image_paths.append(p)

        #pipeline of image preprocessing (preparing-transforming) steps applied in order: crop -> tensor [0, 1] -> normalize [-1, 1]
        self.preprocess = T.Compose([
            T.RandomCrop(patch_size), #cut random 128x128 square from full-res image
            T.ToTensor(), #PIL (0..255) -> tensor [3, H, W] (0.0..1.0)
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), #shift [0, 1] -> [-1, 1] to match gaussian noise
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int): #dunder method - lets us use dataset[idx] like a normal list/array; Dataset calls this automatically whenever it needs the idx-th image (returns x_0, mask, x_masked)
        image = Image.open(self.image_paths[idx]).convert("RGB") #open image on givn index as 3-channel RGB
        if image.width < self.patch_size or image.height < self.patch_size:
            image = TF.resize(image, self.patch_size)
        x_0 = self.preprocess(image) #crop, convert to tensor [3, 128, 128], normalize values to [-1, 1]
        mask = generate_brush_mask(self.patch_size, self.patch_size) #[1, 128, 128], 1 = hole, 0 = known
        x_masked = x_0 * (1.0 - mask) # keep only known background (hole becomes 0.0)

        return x_0, mask, x_masked

if __name__ == "__main__":
    ds = InpaintingDataset("data")
    print(f"Found {len(ds)} images.")
    x_0, mask, x_masked = ds[0] #ds[0] calls ds.__getitem__(0)
    print("x_0:", x_0.shape, "| min/max:", x_0.min().item(), x_0.max().item())
    print("mask:", mask.shape, "| min/max:", mask.min().item(), mask.max().item())
    print("x_masked:", x_masked.shape)