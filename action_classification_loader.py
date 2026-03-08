"""
This script is used to load the action classification dataset.
First we will load grounding results we get track id action start and action end
then load the train.json file to correspond the timespans and get the action class
then load the video get fps go from seconds to frame and use bboxes from pkl file to crop the frames
then apply transforms to the frames and return the frames and the action class

the loader will take as input label dir test or train
"""

#import libraries


import os
import numpy as np
import json
import boto3
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.models as models
import torchvision.datasets as datasets
import torchvision.transforms.functional as F
import pandas as pd
import cv2
import time
import random
import math
import shutil
import logging
import argparse
import sys
import datetime
import io
import pickle
from dataclasses import dataclass

# BoundingBox class for handling bbox operations
@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1

def _expand_box(box: BoundingBox, width: int, height: int) -> BoundingBox:
    """Expand raw box by 10% width and 10% height, then clip to image boundaries"""
    delta_x = int((box.width) * 0.10)
    delta_y = int((box.height) * 0.10)
    x1 = max(0, box.x1 - delta_x)
    y1 = max(0, box.y1 - delta_y)
    x2 = min(width, box.x2 + delta_x)
    y2 = min(height, box.y2 + delta_y)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

s3 = boto3.client('s3')
source_bucket = 'scalable-training-dataset'  # Bucket to read from
prefix_grounding = 'gemini_fine_tuning/32k/grounding_results/' # prefix for grounding results where we get track id action start and action end
prefix_results = 'gemini_fine_tuning/32k/people_masks/' # prefix for people masks where we get bboxes
prefix_videos = 'Simone_28_full/videos' # prefix for videos where we get fps and frames
annotation_file = 'train.json' # annotation file where we get action class

# S3 configuration for saving processed arrays
output_bucket = 'veesion-data-analyses'  # Your S3 bucket for saving
prefix_labels = 'sandbox/mohammed/labels/'  # S3 path for label arrays (using OUTPUT_BUCKET)
prefix_track_ids = 'sandbox/mohammed/track_ids/'  # S3 path for track_ids arrays
transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
action_ids = {'Normal': 0, 'Dissimulation sac': 1, 'Dissimulation haut du corps': 2, 'geste bizarre': 3, 'Dissimulation bas du corps': 4, 'Prise en rafale': 5, 'Regards bizarres': 6, 'Consommation sur place': 7, 'Deblisterage': 8}

class ActionClassificationLoader(data.Dataset):
    def __init__(self, label_dir, work_memory_length,work_memory_sample_rate,transform=None):
        self.label_dir = label_dir
        self.transform = transform
        
        self.work_memory_length = work_memory_length
        self.work_memory_sample_rate = work_memory_sample_rate
        self.load_labels()
        
    def load_labels(self):
        with open('train.json','r') as f:
            data = json.load(f)
        
        
        self.dataset = []
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=output_bucket, Prefix=prefix_labels):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                filename = key.split("/")[-1].split(".")[0]
                grounding_key = os.path.join(prefix_grounding, filename+'mp4_results.json')
                response = s3.get_object(Bucket=source_bucket, Key=grounding_key)
                grounding_data = json.loads(response['Body'].read().decode('utf-8'))
                annotation_data = data[filename+'.mp4']
                for i in range(len(grounding_data)):
                    track_id = grounding_data[i]['track_id']
                    action_start,action_end = grounding_data[i]['timespan'][0],grounding_data[i]['timespan'][1]
                    timespan = grounding_data[i]['timespan']
                    actionstimespan = annotation_data['actions_timespans']
                    for action in actionstimespan.keys():
                        if timespan in actionstimespan[action]:
                            action_class = action
                            break
                    self.dataset.append([filename, track_id, action_start, action_end, action_class])


    def get_cropped_frames(self, filename, track_id, action_start, action_end):
        video_key = os.path.join(prefix_videos, filename+'.mp4')
        video_local_path = f"/tmp/{video_key}"
        s3.download_file(source_bucket, video_key, video_local_path)
        cap = cv2.VideoCapture(video_local_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        action_start = int(action_start * fps)
        action_end = int(action_end * fps)
        pkl_key = os.path.join(prefix_results, filename+'.pkl')
        response = s3.get_object(Bucket=source_bucket, Key=pkl_key)
        pkl_data = pickle.loads(response['Body'].read())

        
        frames = []
        idx = action_start
        cap.set(cv2.CAP_PROP_POS_FRAMES, action_start)
        ret, frame = cap.read()
        while ret and idx <= action_end:
            if idx >= action_start and idx <= action_end:
                if track_id in pkl_data[idx]:
                    bbox, confidence, class_id = pkl_data[idx][track_id]
                    
                    # Create BoundingBox object and expand it by 10%
                    original_box = BoundingBox(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3])
                    expanded_box = _expand_box(original_box, frame.shape[1], frame.shape[0])
                    
                    # Crop frame using expanded bbox
                    frame_cropped = frame[expanded_box.y1:expanded_box.y2, expanded_box.x1:expanded_box.x2]
                    if frame_cropped.size > 0:  # Check if crop is valid
                        frame_cropped = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
                        frame_tensor = self.transform(frame_cropped)
                        frames.append(frame_tensor)
            if idx == action_end:
                break
            ret, frame = cap.read()
            idx += 1
        cap.release()
        os.remove(video_local_path)
        frames = torch.stack(frames)
        return frames,action_start,action_end
    def segment_sampler(self, start, end, num_samples,sample_rate):
        num_frames = end - start + 1
        if num_frames < num_samples:
            indices = np.linspace(start, end, num_frames).astype(np.int32)
        else:
            if num_frames >= num_samples*sample_rate:
                tsart = np.random.randint(0, num_frames - num_samples*sample_rate)
                indices = np.arange(tsart, tsart + num_samples*sample_rate, sample_rate)
            else:
                tsart = 0
                indices = np.linspace(tsart, end, num_frames)
            
        
        return np.sort(indices).astype(np.int32)

    def uniform_sampler(self, start, end, num_samples, sample_rate):
        indices = np.arange(start, end + 1)[::sample_rate]
        padding = num_samples - indices.shape[0]
        if padding > 0:
            indices = np.concatenate((np.zeros(padding), indices))
        return np.sort(indices).astype(np.int32)
    
    

    def __getitem__(self, index):
        session, track_id, action_start, action_end, action_class = self.dataset[index]
        frames,action_start,action_end = self.get_cropped_frames(session, track_id, action_start, action_end)

        work_indices = self.segment_sampler(action_start, action_end, self.work_memory_length,self.work_memory_sample_rate)
        frames = frames[work_indices]
        target = action_ids[action_class]

        
        

        # Get work memory
        

        
        return frames, target

    def __len__(self):
        return len(self.dataset)