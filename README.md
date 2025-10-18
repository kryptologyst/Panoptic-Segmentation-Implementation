# Panoptic Segmentation Implementation

A production-ready implementation of panoptic segmentation using Detectron2, combining semantic and instance segmentation to assign every pixel a class label and distinguish between different instances of objects.

## Features

- **Modern Architecture**: Clean, modular code with type hints and comprehensive documentation
- **Multiple Interfaces**: Command-line interface, Streamlit web app, and Python API
- **Configurable**: YAML-based configuration system
- **Synthetic Data**: Built-in synthetic image generation for testing
- **Comprehensive Testing**: Full test suite with pytest
- **Production Ready**: Logging, error handling, and best practices

## Quick Start

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kryptologyst/Panoptic-Segmentation-Implementation.git
   cd Panoptic-Segmentation-Implementation
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install Detectron2:**
   ```bash
   pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.2/index.html
   ```

### Usage

#### 1. Command Line Interface

Process an image file:
```bash
python cli.py --input path/to/image.jpg --output result.jpg
```

Use synthetic image:
```bash
python cli.py --synthetic --output synthetic_result.jpg
```

Adjust confidence threshold:
```bash
python cli.py --input image.jpg --confidence 0.7 --output result.jpg --stats
```

#### 2. Streamlit Web App

Launch the web interface:
```bash
streamlit run web_app/app.py
```

Then open your browser to `http://localhost:8501`

#### 3. Python API

```python
from src.panoptic_segmentation import PanopticSegmentationModel

# Initialize model
model = PanopticSegmentationModel()

# Process an image
results = model.predict("path/to/image.jpg")

# Get statistics
stats = model.get_segmentation_stats(results)

# Visualize results
model.visualize("path/to/image.jpg", results, save_path="output.jpg")
```

## 📁 Project Structure

```
panoptic-segmentation-implementation/
├── src/                          # Source code
│   ├── panoptic_segmentation.py  # Main implementation
│   └── config.py                 # Configuration management
├── web_app/                      # Streamlit web application
│   └── app.py                    # Web interface
├── config/                       # Configuration files
│   └── config.yaml              # Main configuration
├── data/                         # Data directories
│   ├── input/                   # Input images
│   └── output/                  # Output images
├── models/                       # Saved models
├── logs/                         # Log files
├── tests/                        # Test suite
│   └── test_panoptic_segmentation.py
├── cli.py                        # Command-line interface
├── requirements.txt              # Dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Configuration

The project uses YAML configuration files. Key settings in `config/config.yaml`:

```yaml
model:
  name: "COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml"
  confidence_threshold: 0.5
  device: "auto"  # auto, cuda, cpu

data:
  input_dir: "data/input"
  output_dir: "data/output"
  supported_formats: ["jpg", "jpeg", "png", "bmp", "tiff"]

visualization:
  figure_size: [12, 8]
  save_results: true
  show_results: true
```

## Testing

Run the test suite:
```bash
pytest tests/ -v
```

Run with coverage:
```bash
pytest tests/ --cov=src --cov-report=html
```

## What is Panoptic Segmentation?

Panoptic segmentation combines two computer vision tasks:

1. **Semantic Segmentation**: Assigns class labels to every pixel (e.g., "road", "sky", "person")
2. **Instance Segmentation**: Distinguishes between different instances of the same class (e.g., "person 1", "person 2")

**Panoptic Segmentation** = Semantic + Instance Segmentation

### Key Benefits:
- **Complete Scene Understanding**: Every pixel is labeled and every object instance is identified
- **Autonomous Driving**: Essential for understanding complex traffic scenes
- **Mixed Reality**: Enables precise object tracking and interaction
- **Robotics**: Critical for navigation and manipulation tasks

## 🔧 Advanced Usage

### Custom Model Configuration

```python
from src.panoptic_segmentation import PanopticSegmentationModel

# Use different model
model = PanopticSegmentationModel(
    model_name="COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml",
    confidence_threshold=0.7,
    device="cuda"
)
```

### Batch Processing

```python
import os
from pathlib import Path

model = PanopticSegmentationModel()
input_dir = Path("data/input")
output_dir = Path("data/output")

for image_path in input_dir.glob("*.jpg"):
    results = model.predict(str(image_path))
    output_path = output_dir / f"segmented_{image_path.name}"
    model.visualize(str(image_path), results, save_path=str(output_path), show=False)
```

### Custom Synthetic Images

```python
from src.panoptic_segmentation import create_synthetic_image

# Create custom synthetic image
custom_image = create_synthetic_image(width=800, height=600)
```

## Troubleshooting

### Common Issues

1. **Detectron2 Installation Issues**:
   ```bash
   # Try different CUDA versions
   pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu117/torch2.0/index.html
   ```

2. **CUDA Out of Memory**:
   - Reduce image size
   - Use CPU: `--device cpu`
   - Process images in smaller batches

3. **Import Errors**:
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version compatibility (3.8+)

### Performance Tips

- **GPU Acceleration**: Ensure CUDA is properly installed for GPU acceleration
- **Image Size**: Larger images take more memory and time
- **Batch Processing**: Process multiple images in sequence for efficiency

## Performance Metrics

The implementation provides detailed segmentation statistics:

- **Total Segments**: Number of unique regions identified
- **Instances**: Count of individual object instances
- **Stuff Regions**: Count of background/stuff regions
- **Processing Time**: Inference and visualization timing

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests for new functionality
5. Run the test suite: `pytest tests/`
6. Commit your changes: `git commit -am 'Add feature'`
7. Push to the branch: `git push origin feature-name`
8. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Detectron2**: Facebook AI Research's computer vision platform
- **COCO Dataset**: Common Objects in Context dataset
- **PyTorch**: Deep learning framework
- **Streamlit**: Web application framework

## References

- [Detectron2 Documentation](https://detectron2.readthedocs.io/)
- [Panoptic Segmentation Paper](https://arxiv.org/abs/1801.00868)
- [COCO Dataset](https://cocodataset.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)

---

**Note**: This implementation uses pre-trained models from Detectron2. For production use, consider fine-tuning on your specific domain data for better performance.
# Panoptic-Segmentation-Implementation
