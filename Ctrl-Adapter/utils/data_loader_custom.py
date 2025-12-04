"""
Custom data loader for Ctrl-Adapter training with pre-computed masks.

This loader:
- Loads video frames from individual image files (not mp4)
- Uses pre-computed SAM2 masks as conditioning images
- Supports the pisabench/real dataset structure
"""

import os
import json
import random
import numpy as np
from PIL import Image
from glob import glob
from einops import rearrange

import torch 
from torch.utils.data import Dataset
import torchvision.transforms as T

from utils.utils import center_crop_and_resize, image_to_tensor
from utils.utils_i2vgenxl import _resize_bilinear


class MaskVideoLoader(Dataset):
    """
    Data loader for video frames with pre-computed mask conditioning.
    
    Expected directory structure:
    - frames_path: /path/to/frames/
        - 0000/
            - 00000.jpg, 00001.jpg, ...
            - clip_info.json (contains {"prompt": "..."})
        - 0001/
            - ...
    - masks_path: /path/to/masks/
        - 0000/
            - mask_00000.png, mask_00001.png, ...
            - metadata.json
        - 0001/
            - ...
    """
    
    def __init__(
        self,
        width: int = 512,
        height: int = 512,
        n_sample_frames: int = 16,
        output_fps: int = 16,
        frames_path: str = "/root/data/pisabench/real",
        masks_path: str = "/root/sam2_outputs",
        model_name: str = "i2vgenxl",
        use_empty_prompt: bool = False,
        frame_skip: int = 5,  # Sample every Nth frame (120fps / 5 = 24fps effective)
        split: str = "train",  # "train" or "test"
        test_size: int = 15,   # Number of videos to reserve for test set
        **kwargs
    ):
        self.width = width
        self.height = height
        self.n_sample_frames = n_sample_frames
        self.output_fps = output_fps
        self.model_name = model_name
        self.use_empty_prompt = use_empty_prompt
        self.frame_skip = frame_skip  # Sample every Nth frame
        self.split = split
        self.test_size = test_size
        
        self.frames_path = frames_path
        self.masks_path = masks_path
        
        # Find all video folders that have both frames and masks
        all_video_folders = self._find_valid_video_folders()
        
        # Split into train and test (last test_size videos are test set)
        if split == "train":
            self.video_folders = all_video_folders[:-test_size]
            print(f"Found {len(self.video_folders)} training videos (excluding last {test_size} for test)")
        else:
            self.video_folders = all_video_folders[-test_size:]
            print(f"Found {len(self.video_folders)} test videos")
        
        # Shuffle with fixed seed (for training only)
        if split == "train":
            random.seed(42)
            random.shuffle(self.video_folders)
        
        # Set backbone-specific parameters
        if self.model_name == 'i2vgenxl':
            self.tokenizer = kwargs['tokenizer']
            self.feature_extractor = kwargs['feature_extractor']
            self.image_processor = kwargs['image_processor']
        elif self.model_name == 'svd':
            self.tokenizer = kwargs['tokenizer']
            self.feature_extractor = kwargs['feature_extractor']
            self.image_processor = kwargs['image_processor']
    
    def _find_valid_video_folders(self):
        """Find video folders that have both frames and corresponding masks."""
        valid_folders = []
        
        # List all folders in frames_path
        if not os.path.exists(self.frames_path):
            raise ValueError(f"Frames path does not exist: {self.frames_path}")
        
        for folder_name in sorted(os.listdir(self.frames_path)):
            frames_folder = os.path.join(self.frames_path, folder_name)
            masks_folder = os.path.join(self.masks_path, folder_name)
            
            if not os.path.isdir(frames_folder):
                continue
                
            # Check if masks folder exists
            if not os.path.exists(masks_folder):
                continue
            
            # Check if we have enough frames
            frame_files = sorted(glob(os.path.join(frames_folder, "*.jpg")))
            mask_files = sorted(glob(os.path.join(masks_folder, "mask_*.png")))
            
            if len(frame_files) >= self.n_sample_frames and len(mask_files) >= self.n_sample_frames:
                # Load prompt from clip_info.json or metadata.json
                prompt = self._load_prompt(frames_folder, masks_folder)
                if prompt is not None:
                    valid_folders.append({
                        'folder_name': folder_name,
                        'frames_folder': frames_folder,
                        'masks_folder': masks_folder,
                        'frame_files': frame_files,
                        'mask_files': mask_files,
                        'prompt': prompt
                    })
        
        return valid_folders
    
    def _load_prompt(self, frames_folder, masks_folder):
        """Load prompt from clip_info.json or metadata.json."""
        # Try clip_info.json first
        clip_info_path = os.path.join(frames_folder, "clip_info.json")
        if os.path.exists(clip_info_path):
            with open(clip_info_path, 'r') as f:
                data = json.load(f)
                if 'prompt' in data:
                    return data['prompt']
        
        # Try metadata.json in masks folder
        metadata_path = os.path.join(masks_folder, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                data = json.load(f)
                if 'prompt' in data:
                    return data['prompt']
        
        # Default prompt if none found
        return "A video clip."
    
    def _sample_frame_indices(self, total_frames):
        """
        Sample every Nth frame (frame_skip) until we have n_sample_frames.
        
        For example, with frame_skip=5 (120fps video -> 24fps effective):
        - If n_sample_frames=8: indices = [0, 5, 10, 15, 20, 25, 30, 35]
        - If n_sample_frames=16: indices = [0, 5, 10, 15, ..., 70, 75]
        
        This gives us frames at 24fps from a 120fps source video.
        """
        # Calculate indices: sample every frame_skip frames
        indices = [i * self.frame_skip for i in range(self.n_sample_frames)]
        
        # Make sure we don't exceed available frames
        max_needed_frame = indices[-1] if indices else 0
        
        if max_needed_frame >= total_frames:
            # Not enough frames - scale down or repeat last available frame
            if total_frames >= self.n_sample_frames:
                # Use available frames with adjusted step
                step = (total_frames - 1) / (self.n_sample_frames - 1)
                indices = [int(round(i * step)) for i in range(self.n_sample_frames)]
            else:
                # Very short video - use all frames and repeat last
                indices = list(range(total_frames))
                while len(indices) < self.n_sample_frames:
                    indices.append(indices[-1])
        
        return indices
    
    def _load_frames_and_masks(self, video_info):
        """Load sampled frames and corresponding masks."""
        frame_files = video_info['frame_files']
        mask_files = video_info['mask_files']
        
        # Sample frame indices
        indices = self._sample_frame_indices(min(len(frame_files), len(mask_files)))
        
        images_pil = []
        masks_pil = []
        
        for idx in indices:
            # Load frame
            frame_path = frame_files[idx]
            frame = Image.open(frame_path).convert('RGB')
            frame = center_crop_and_resize(frame, (self.width, self.height))
            images_pil.append(frame)
            
            # Load corresponding mask
            mask_path = mask_files[idx]
            mask = Image.open(mask_path).convert('L')  # Convert to grayscale
            mask = center_crop_and_resize(mask, (self.width, self.height))
            # Convert mask to 3-channel RGB (grayscale repeated)
            mask_array = np.array(mask)
            mask_rgb = np.stack([mask_array, mask_array, mask_array], axis=2)
            masks_pil.append(Image.fromarray(mask_rgb))
        
        # Convert frames to tensor
        pixel_values = torch.stack([image_to_tensor(x) for x in images_pil])
        
        return images_pil, masks_pil, pixel_values
    
    @staticmethod
    def __getname__():
        return 'mask_video_folder'
    
    def __len__(self):
        return len(self.video_folders)
    
    def __getitem__(self, index):
        while True:
            try:
                video_info = self.video_folders[index]
                images_pil, masks_pil, frames = self._load_frames_and_masks(video_info)
                prompt = video_info['prompt']
                break
            except Exception as e:
                print(f"Error loading video {index}: {e}")
                index = random.randint(0, len(self.video_folders) - 1)
        
        # Get prompt
        text = "" if self.use_empty_prompt else prompt
        
        if self.model_name == 'i2vgenxl':
            input_ids = self.tokenizer(
                text,
                padding="do_not_pad",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
            ).input_ids
            
            # Process first frame for embeddings
            image = _resize_bilinear(
                images_pil[0],
                (self.feature_extractor.crop_size["width"], self.feature_extractor.crop_size["height"])
            )
            image = self.image_processor.pil_to_numpy(image)
            image = self.image_processor.numpy_to_pt(image)
            
            image_for_embeddings = self.feature_extractor(
                images=image,
                do_normalize=True,
                do_center_crop=False,
                do_resize=False,
                do_rescale=False,
                return_tensors="pt",
            ).pixel_values
            
            image_for_latents = self.image_processor.preprocess(images_pil[0])
            
            return {
                "frames": frames,
                "images_pil": images_pil,
                "masks_pil": masks_pil,  # Pre-computed masks for conditioning
                "input_ids": input_ids,
                "image_for_embeddings": image_for_embeddings,
                "image_for_latents": image_for_latents,
            }
        
        elif self.model_name == 'svd':
            from utils.utils_svd import _resize_with_antialiasing
            
            input_ids = self.tokenizer(
                text,
                padding="do_not_pad",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
            ).input_ids
            
            image = self.image_processor.pil_to_numpy(images_pil[0])
            image = self.image_processor.numpy_to_pt(image)
            
            image = image * 2.0 - 1.0
            image = _resize_with_antialiasing(image, (224, 224))
            image = (image + 1.0) / 2.0
            
            image_for_embeddings = self.feature_extractor(
                images=image,
                do_normalize=True,
                do_center_crop=False,
                do_resize=False,
                do_rescale=False,
                return_tensors="pt",
            ).pixel_values
            
            image_for_latents = self.image_processor.preprocess(
                images_pil[0],
                height=self.height,
                width=self.width
            )
            
            return {
                "frames": frames,
                "images_pil": images_pil,
                "masks_pil": masks_pil,
                "input_ids": input_ids,
                "image_for_embeddings": image_for_embeddings,
                "image_for_latents": image_for_latents,
            }

