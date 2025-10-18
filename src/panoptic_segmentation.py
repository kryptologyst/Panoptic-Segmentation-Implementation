"""
Panoptic Segmentation Implementation

This module provides a modern implementation of panoptic segmentation using Detectron2,
combining semantic and instance segmentation to assign every pixel a class label
and distinguish between different instances of objects.

Author: AI Assistant
Date: 2024
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

try:
    from detectron2.config import get_cfg
    from detectron2.data import MetadataCatalog
    from detectron2.engine import DefaultPredictor
    from detectron2 import model_zoo
    from detectron2.utils.visualizer import Visualizer
except ImportError:
    raise ImportError(
        "Detectron2 is not installed. Please install it using:\n"
        "pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.2/index.html"
    )

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PanopticSegmentationModel:
    """
    A modern panoptic segmentation model using Detectron2.
    
    This class provides methods to load models, perform inference, and visualize
    panoptic segmentation results on images.
    """
    
    def __init__(
        self,
        model_name: str = "COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml",
        confidence_threshold: float = 0.5,
        device: Optional[str] = None
    ) -> None:
        """
        Initialize the panoptic segmentation model.
        
        Args:
            model_name: Name of the Detectron2 model to use
            confidence_threshold: Minimum confidence threshold for instances
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor: Optional[DefaultPredictor] = None
        self.cfg = None
        
        logger.info(f"Initializing PanopticSegmentationModel with device: {self.device}")
        self._setup_model()
    
    def _setup_model(self) -> None:
        """Set up the Detectron2 model configuration and predictor."""
        try:
            # Get configuration
            self.cfg = get_cfg()
            self.cfg.merge_from_file(model_zoo.get_config_file(self.model_name))
            self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(self.model_name)
            self.cfg.MODEL.DEVICE = self.device
            self.cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = self.confidence_threshold
            
            # Create predictor
            self.predictor = DefaultPredictor(self.cfg)
            logger.info(f"Model loaded successfully: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to setup model: {e}")
            raise
    
    def predict(self, image: Union[str, np.ndarray, Image.Image]) -> Dict:
        """
        Perform panoptic segmentation on an image.
        
        Args:
            image: Input image as file path, numpy array, or PIL Image
            
        Returns:
            Dictionary containing panoptic segmentation results
        """
        if self.predictor is None:
            raise ValueError("Model not initialized. Call _setup_model() first.")
        
        # Load and preprocess image
        image_array = self._load_image(image)
        
        logger.info(f"Running inference on image with shape: {image_array.shape}")
        
        # Run inference
        outputs = self.predictor(image_array)
        
        return {
            'panoptic_seg': outputs["panoptic_seg"],
            'segments_info': outputs.get("segments_info", []),
            'image_shape': image_array.shape
        }
    
    def _load_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Load and convert image to the format expected by Detectron2.
        
        Args:
            image: Input image in various formats
            
        Returns:
            Image as numpy array in BGR format
        """
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image file not found: {image}")
            image_array = cv2.imread(image)
            if image_array is None:
                raise ValueError(f"Could not load image: {image}")
                
        elif isinstance(image, Image.Image):
            # Convert PIL to numpy array
            image_array = np.array(image)
            # Convert RGB to BGR for OpenCV
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
                
        elif isinstance(image, np.ndarray):
            image_array = image.copy()
            # Ensure BGR format
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                # Assume RGB if not already BGR
                image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        return image_array
    
    def visualize(
        self,
        image: Union[str, np.ndarray, Image.Image],
        results: Optional[Dict] = None,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> np.ndarray:
        """
        Visualize panoptic segmentation results.
        
        Args:
            image: Input image
            results: Segmentation results (if None, will run inference)
            save_path: Path to save the visualization
            show: Whether to display the result
            
        Returns:
            Visualization image as numpy array
        """
        if results is None:
            results = self.predict(image)
        
        # Load original image for visualization
        image_array = self._load_image(image)
        
        # Extract segmentation data
        panoptic_seg, segments_info = results['panoptic_seg']
        
        # Create visualizer
        metadata = MetadataCatalog.get(self.cfg.DATASETS.TRAIN[0])
        v = Visualizer(image_array[:, :, ::-1], metadata, scale=1.0)
        
        # Draw panoptic segmentation
        out = v.draw_panoptic_seg_predictions(panoptic_seg.to("cpu"), segments_info)
        result_image = out.get_image()
        
        # Save if requested
        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
            logger.info(f"Visualization saved to: {save_path}")
        
        # Display if requested
        if show:
            plt.figure(figsize=(12, 8))
            plt.imshow(result_image)
            plt.title("Panoptic Segmentation Output")
            plt.axis('off')
            plt.show()
        
        return result_image
    
    def get_segmentation_stats(self, results: Dict) -> Dict:
        """
        Get statistics about the segmentation results.
        
        Args:
            results: Segmentation results from predict()
            
        Returns:
            Dictionary with segmentation statistics
        """
        panoptic_seg, segments_info = results['panoptic_seg']
        
        # Count unique segments
        unique_segments = torch.unique(panoptic_seg).cpu().numpy()
        num_segments = len(unique_segments)
        
        # Count instances vs stuff
        instance_count = sum(1 for seg in segments_info if seg.get('isthing', False))
        stuff_count = num_segments - instance_count
        
        stats = {
            'total_segments': num_segments,
            'instances': instance_count,
            'stuff_regions': stuff_count,
            'image_shape': results['image_shape'],
            'segments_info': segments_info
        }
        
        logger.info(f"Segmentation stats: {instance_count} instances, {stuff_count} stuff regions")
        return stats


def create_synthetic_image(width: int = 640, height: int = 480) -> np.ndarray:
    """
    Create a synthetic test image for panoptic segmentation.
    
    Args:
        width: Image width
        height: Image height
        
    Returns:
        Synthetic image as numpy array
    """
    # Create a simple synthetic scene
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Sky (blue)
    image[:height//3, :] = [135, 206, 235]  # Sky blue
    
    # Ground (green)
    image[height//3:, :] = [34, 139, 34]   # Forest green
    
    # Add some simple shapes to simulate objects
    # Rectangle (building)
    cv2.rectangle(image, (100, height//4), (200, height//2), (139, 69, 19), -1)
    
    # Circle (ball)
    cv2.circle(image, (400, height//2), 30, (255, 0, 0), -1)
    
    # Triangle (tree)
    pts = np.array([[500, height//2], [480, height//3], [520, height//3]], np.int32)
    cv2.fillPoly(image, [pts], (0, 100, 0))
    
    return image


def main() -> None:
    """Main function to demonstrate panoptic segmentation."""
    try:
        # Initialize model
        model = PanopticSegmentationModel()
        
        # Create synthetic image if no real image is available
        synthetic_image = create_synthetic_image()
        
        # Save synthetic image
        cv2.imwrite("data/synthetic_test_image.jpg", synthetic_image)
        
        # Run inference
        logger.info("Running panoptic segmentation on synthetic image...")
        results = model.predict(synthetic_image)
        
        # Get statistics
        stats = model.get_segmentation_stats(results)
        logger.info(f"Segmentation completed: {stats}")
        
        # Visualize results
        model.visualize(synthetic_image, results, save_path="data/panoptic_result.jpg")
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        raise


if __name__ == "__main__":
    main()
