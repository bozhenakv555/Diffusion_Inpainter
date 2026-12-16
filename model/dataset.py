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

    strokes_num = random.randint(1, 5) 

    for brush_stroke in range(strokes_num): #spravime 1-5 tahov pre masku
        brush_width = random.randint(10, 20)
        pINstr_num = random.randint(3, 90) 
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



