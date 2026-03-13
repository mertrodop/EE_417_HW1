import os
import re
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt

class SugarbeetsDataset(Dataset):
    def __init__(self, root_dir, split='train', use_nir=True, img_size=512, transform=None):
        self.root_dir = root_dir
        self.split = split
        self.use_nir = use_nir
        self.img_size = img_size
        self.transform = transform

        self.rgb_dir  = os.path.join(root_dir, 'rgb')
        self.nir_dir  = os.path.join(root_dir, 'nir')
        self.mask_dir = os.path.join(root_dir, 'annotations')

        self.samples = self._load_samples()
        print(f"Loaded {len(self.samples)} valid samples for '{split}' split.")

    def _load_samples(self):
        if not os.path.exists(self.rgb_dir):
            raise FileNotFoundError(f"Missing RGB directory: {self.rgb_dir}")

        def get_id(filename):
            nums = re.findall(r'\d+', os.path.splitext(filename)[0])
            return int(nums[-1]) if nums else None

        def build_map(folder):
            files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            return {get_id(f): f for f in files if get_id(f) is not None}

        rgb_map  = build_map(self.rgb_dir)
        mask_map = build_map(self.mask_dir)
        nir_map  = build_map(self.nir_dir) if self.use_nir else {}

        if self.use_nir:
            common_ids = sorted(set(rgb_map) & set(mask_map) & set(nir_map))
        else:
            common_ids = sorted(set(rgb_map) & set(mask_map))

        split_idx = int(len(common_ids) * 0.8)
        indices = common_ids[:split_idx] if self.split == 'train' else common_ids[split_idx:]

        samples = []
        for fid in indices:
            samples.append({
                'id':   fid,
                'rgb':  os.path.join(self.rgb_dir,  rgb_map[fid]),
                'nir':  os.path.join(self.nir_dir,  nir_map[fid]) if self.use_nir else None,
                'mask': os.path.join(self.mask_dir, mask_map[fid]),
            })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        rgb = Image.open(sample['rgb']).convert('RGB').resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = Image.open(sample['mask']).convert('RGB').resize((self.img_size, self.img_size), Image.NEAREST)
        
        rgb = np.array(rgb)
        mask = np.array(mask)
        
        if self.use_nir:
            nir = Image.open(sample['nir']).convert('L').resize((self.img_size, self.img_size), Image.BILINEAR)
            nir = np.array(nir)[..., np.newaxis] 
            image = np.concatenate([rgb, nir], axis=-1) 
        else:
            image = rgb
            
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        class_mask = np.zeros(mask.shape[:2], dtype=np.int64)
        class_mask[np.all(mask == [255, 0, 0], axis=-1)] = 1 
        class_mask[np.all(mask == [0, 0, 255], axis=-1)] = 2  
        
        return image, torch.from_numpy(class_mask)

    def get_class_weights(self):
        print("Calculating class weights...")
        original_transform = self.transform
        self.transform = None  # suppress augmentations so masks are not altered
        try:
            class_counts = torch.zeros(3, dtype=torch.long)
            for i in range(len(self)):
                # We only need the mask to count classes
                _, mask = self[i]
                # Vectorized counting using bincount
                class_counts += torch.bincount(mask.flatten(), minlength=3)
        finally:
            self.transform = original_transform  # always restore

        class_counts = class_counts.float()
        weights = class_counts.sum() / (3 * class_counts + 1e-6)
        return weights / weights.sum()

    def print_class_frequencies(self, class_names=('background', 'sugarbeet', 'weed')):
        print(f"Class frequencies for '{self.split}' split:")
        original_transform = self.transform
        self.transform = None
        try:
            counts = torch.zeros(len(class_names), dtype=torch.long)
            for i in range(len(self)):
                _, mask = self[i]
                counts += torch.bincount(mask.flatten(), minlength=len(class_names))
        finally:
            self.transform = original_transform
        total = counts.sum().item()
        for i, name in enumerate(class_names):
            print(f"  Class {i} ({name}): {counts[i]:>10,d} pixels  ({100*counts[i]/total:.2f}%)")