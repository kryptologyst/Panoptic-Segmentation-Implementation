"""
Test suite for panoptic segmentation implementation.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# Add src directory to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from panoptic_segmentation import PanopticSegmentationModel, create_synthetic_image
from config import Config


class TestPanopticSegmentationModel:
    """Test cases for PanopticSegmentationModel."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = PanopticSegmentationModel()
        assert model.predictor is not None
        assert model.cfg is not None
        assert model.device in ["cuda", "cpu"]
    
    def test_model_initialization_with_custom_params(self):
        """Test model initialization with custom parameters."""
        model = PanopticSegmentationModel(
            confidence_threshold=0.7,
            device="cpu"
        )
        assert model.confidence_threshold == 0.7
        assert model.device == "cpu"
    
    def test_create_synthetic_image(self):
        """Test synthetic image creation."""
        image = create_synthetic_image(320, 240)
        assert image.shape == (240, 320, 3)
        assert image.dtype == np.uint8
        assert np.all(image >= 0) and np.all(image <= 255)
    
    def test_load_image_from_array(self):
        """Test loading image from numpy array."""
        model = PanopticSegmentationModel()
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        loaded_image = model._load_image(test_image)
        assert loaded_image.shape == test_image.shape
        assert loaded_image.dtype == np.uint8
    
    def test_load_image_from_pil(self):
        """Test loading image from PIL Image."""
        from PIL import Image
        
        model = PanopticSegmentationModel()
        pil_image = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
        
        loaded_image = model._load_image(pil_image)
        assert loaded_image.shape == (100, 100, 3)
        assert loaded_image.dtype == np.uint8
    
    def test_predict_synthetic_image(self):
        """Test prediction on synthetic image."""
        model = PanopticSegmentationModel()
        synthetic_image = create_synthetic_image(320, 240)
        
        results = model.predict(synthetic_image)
        
        assert "panoptic_seg" in results
        assert "segments_info" in results
        assert "image_shape" in results
        assert results["image_shape"] == (240, 320, 3)
    
    def test_get_segmentation_stats(self):
        """Test segmentation statistics."""
        model = PanopticSegmentationModel()
        synthetic_image = create_synthetic_image(320, 240)
        
        results = model.predict(synthetic_image)
        stats = model.get_segmentation_stats(results)
        
        assert "total_segments" in stats
        assert "instances" in stats
        assert "stuff_regions" in stats
        assert "image_shape" in stats
        assert "segments_info" in stats
        
        assert stats["total_segments"] >= 0
        assert stats["instances"] >= 0
        assert stats["stuff_regions"] >= 0
    
    def test_visualize_results(self):
        """Test visualization of results."""
        model = PanopticSegmentationModel()
        synthetic_image = create_synthetic_image(320, 240)
        
        results = model.predict(synthetic_image)
        result_image = model.visualize(synthetic_image, results, show=False)
        
        assert isinstance(result_image, np.ndarray)
        assert len(result_image.shape) == 3
        assert result_image.shape[2] == 3  # RGB


class TestConfig:
    """Test cases for Config class."""
    
    def test_config_initialization(self):
        """Test config initialization."""
        config = Config()
        assert isinstance(config._config, dict)
    
    def test_config_get_method(self):
        """Test config get method."""
        config = Config()
        
        # Test with default value
        value = config.get("nonexistent.key", "default")
        assert value == "default"
        
        # Test with existing value
        config.set("test.key", "test_value")
        value = config.get("test.key")
        assert value == "test_value"
    
    def test_config_set_method(self):
        """Test config set method."""
        config = Config()
        
        config.set("test.nested.key", "value")
        assert config.get("test.nested.key") == "value"
    
    def test_config_properties(self):
        """Test config properties."""
        config = Config()
        
        # Test that properties return strings
        assert isinstance(config.model_name, str)
        assert isinstance(config.confidence_threshold, float)
        assert isinstance(config.device, str)
        assert isinstance(config.input_dir, str)
        assert isinstance(config.output_dir, str)


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_synthetic(self):
        """Test end-to-end processing with synthetic image."""
        model = PanopticSegmentationModel()
        synthetic_image = create_synthetic_image(320, 240)
        
        # Run prediction
        results = model.predict(synthetic_image)
        
        # Get statistics
        stats = model.get_segmentation_stats(results)
        
        # Visualize
        result_image = model.visualize(synthetic_image, results, show=False)
        
        # Verify all steps completed successfully
        assert results is not None
        assert stats is not None
        assert result_image is not None
        
        # Verify output image has reasonable dimensions
        assert result_image.shape[0] > 0
        assert result_image.shape[1] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
