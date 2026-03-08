"""
Utilities for downloading models from S3
"""
import boto3
import os
from typing import Optional

def download_s3_model(s3_path: str, local_path: str) -> bool:
    """
    Download model from S3 to local path
    
    Args:
        s3_path: S3 path (e.g., 's3://bucket/path/model.pth')
        local_path: Local path to save the model
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Parse S3 path
        if not s3_path.startswith('s3://'):
            raise ValueError(f"Invalid S3 path: {s3_path}")
        
        # Remove 's3://' and split bucket and key
        s3_path = s3_path[5:]  # Remove 's3://'
        bucket_name, key = s3_path.split('/', 1)
        
        # Create S3 client
        s3_client = boto3.client('s3')
        
        # Create local directory if it doesn't exist
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        
        # Download file
        print(f"Downloading {s3_path} to {local_path}")
        s3_client.download_file(bucket_name, key, local_path)
        print(f"Successfully downloaded to {local_path}")
        
        return True
        
    except Exception as e:
        print(f"Error downloading {s3_path}: {e}")
        return False


def get_local_model_path(s3_path: str, local_dir: str = "./pretrained_models") -> str:
    """
    Get local path for S3 model, downloading if necessary
    
    Args:
        s3_path: S3 path to the model
        local_dir: Local directory to store models
        
    Returns:
        Local path to the model
    """
    # Extract filename from S3 path
    filename = s3_path.split('/')[-1]
    local_path = os.path.join(local_dir, filename)
    
    # Download if not exists
    if not os.path.exists(local_path):
        success = download_s3_model(s3_path, local_path)
        if not success:
            print(f"Failed to download {s3_path}, using random initialization")
            return None
    
    return local_path


# Predefined model paths (all using S3)
MODEL_PATHS = {
    'resnext101_kinetics': 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/resnext-101-kinetics.pth',
    'x3d_m_kinetics': 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/x3d_multigrid_kinetics_fb_pretrained.pt',
    'i3d_imagenet': 's3://veesion-data-analyses/sandbox/mohammed/pretrained_weights/rgb_imagenet.pt',
}

