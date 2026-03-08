"""
Utilities for saving and loading checkpoints to/from S3
"""
import boto3
import os
import torch
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class S3CheckpointManager:
    """Manages checkpoint saving and loading to/from S3"""
    
    def __init__(self, s3_bucket: str = 'veesion-data-analyses', 
                 s3_prefix: str = 'sandbox/mohammed/checkpoints'):
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        self.s3_client = boto3.client('s3')
    
    def save_checkpoint(self, checkpoint: Dict[str, Any], 
                       model_name: str, epoch: int, 
                       is_best: bool = False) -> str:
        """
        Save checkpoint directly to S3 only (no local storage)
        
        Args:
            checkpoint: Checkpoint dictionary
            model_name: Name of the model
            epoch: Current epoch
            is_best: Whether this is the best model
            
        Returns:
            S3 path to the saved checkpoint
        """
        # Create temporary file in memory
        import io
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        
        # Save to S3
        s3_key = f"{self.s3_prefix}/{model_name}/checkpoint_epoch_{epoch}.pth"
        self.s3_client.upload_fileobj(buffer, self.s3_bucket, s3_key)
        s3_path = f"s3://{self.s3_bucket}/{s3_key}"
        logger.info(f"Saved checkpoint to S3: {s3_path}")
        
        # Save best model if applicable
        if is_best:
            best_buffer = io.BytesIO()
            torch.save(checkpoint, best_buffer)
            best_buffer.seek(0)
            
            best_s3_key = f"{self.s3_prefix}/{model_name}/best_model.pth"
            self.s3_client.upload_fileobj(best_buffer, self.s3_bucket, best_s3_key)
            best_s3_path = f"s3://{self.s3_bucket}/{best_s3_key}"
            logger.info(f"Saved best model to S3: {best_s3_path}")
            
            return best_s3_path
        
        return s3_path
    
    def load_checkpoint(self, checkpoint_path: str) -> Optional[Dict[str, Any]]:
        """
        Load checkpoint from S3 or local path
        
        Args:
            checkpoint_path: Path to checkpoint (S3 or local)
            
        Returns:
            Checkpoint dictionary or None if failed
        """
        try:
            if checkpoint_path.startswith('s3://'):
                # Download from S3
                local_path = self._download_from_s3(checkpoint_path)
                if local_path is None:
                    return None
            else:
                local_path = checkpoint_path
            
            # Load checkpoint
            checkpoint = torch.load(local_path, map_location='cpu')
            logger.info(f"Loaded checkpoint from: {checkpoint_path}")
            return checkpoint
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint from {checkpoint_path}: {e}")
            return None
    
    def _download_from_s3(self, s3_path: str) -> Optional[str]:
        """Download file from S3 to local temporary location"""
        try:
            # Parse S3 path
            if not s3_path.startswith('s3://'):
                raise ValueError(f"Invalid S3 path: {s3_path}")
            
            s3_path = s3_path[5:]  # Remove 's3://'
            bucket_name, key = s3_path.split('/', 1)
            
            # Create local temporary file
            local_path = f"./temp_checkpoint_{os.path.basename(key)}"
            
            # Download
            self.s3_client.download_file(bucket_name, key, local_path)
            logger.info(f"Downloaded checkpoint from S3: {s3_path}")
            
            return local_path
            
        except Exception as e:
            logger.error(f"Failed to download from S3 {s3_path}: {e}")
            return None
    
    def list_checkpoints(self, model_name: str) -> list:
        """List available checkpoints for a model"""
        try:
            prefix = f"{self.s3_prefix}/{model_name}/"
            response = self.s3_client.list_objects_v2(
                Bucket=self.s3_bucket,
                Prefix=prefix
            )
            
            checkpoints = []
            if 'Contents' in response:
                for obj in response['Contents']:
                    key = obj['Key']
                    if key.endswith('.pth'):
                        s3_path = f"s3://{self.s3_bucket}/{key}"
                        checkpoints.append(s3_path)
            
            return sorted(checkpoints)
            
        except Exception as e:
            logger.error(f"Failed to list checkpoints for {model_name}: {e}")
            return []
    
    def get_latest_checkpoint(self, model_name: str) -> Optional[str]:
        """Get the latest checkpoint for a model"""
        checkpoints = self.list_checkpoints(model_name)
        if not checkpoints:
            return None
        
        # Sort by modification time (latest first)
        try:
            prefix = f"{self.s3_prefix}/{model_name}/"
            response = self.s3_client.list_objects_v2(
                Bucket=self.s3_bucket,
                Prefix=prefix
            )
            
            if 'Contents' not in response:
                return None
            
            # Sort by LastModified
            latest_obj = max(response['Contents'], key=lambda x: x['LastModified'])
            latest_key = latest_obj['Key']
            
            return f"s3://{self.s3_bucket}/{latest_key}"
            
        except Exception as e:
            logger.error(f"Failed to get latest checkpoint for {model_name}: {e}")
            return None


def create_checkpoint_manager() -> S3CheckpointManager:
    """Create a checkpoint manager instance"""
    return S3CheckpointManager()
