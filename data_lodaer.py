import torch
from torch.utils.data import DataLoader, Subset
from create_data_set import SugarbeetsDataset
import albumentations as A

def get_transforms(use_nir=True):
    transforms = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.GridDistortion(p=0.2),
    ]
    
    # Color jitter only works mathematically on 3-channel RGB
    if not use_nir:
        transforms.append(A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3))
        
    return A.Compose(transforms, additional_targets={'mask': 'mask'})

def get_dataloaders(data_dir, batch_size=8, val_split=0.2, use_nir=True, num_workers=4, seed=42, transform='default'):
    if transform == 'default':
        train_transform = get_transforms(use_nir=use_nir)
    else:
        train_transform = transform  # None or a custom A.Compose

    train_ds_aug = SugarbeetsDataset(data_dir, split='train', use_nir=use_nir, transform=train_transform)
    train_ds_clean = SugarbeetsDataset(data_dir, split='train', use_nir=use_nir, transform=None)
    test_ds = SugarbeetsDataset(data_dir, split='test', use_nir=use_nir, transform=None)
    
    dataset_size = len(train_ds_aug)
    split = int(dataset_size * val_split)

    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_size, generator=gen).tolist()
    
    train_subset = Subset(train_ds_aug, indices[split:])
    val_subset = Subset(train_ds_clean, indices[:split])
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    print(f"Data split -> Train: {len(train_subset)} | Val: {len(val_subset)} | Test: {len(test_ds)}")
    
    return train_loader, val_loader, test_loader, train_ds_clean