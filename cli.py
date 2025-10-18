"""
Command-line interface for panoptic segmentation.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from panoptic_segmentation import PanopticSegmentationModel
from config import Config


def create_synthetic_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic test image."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Sky
    image[:height//3, :] = [135, 206, 235]
    
    # Ground
    image[height//3:, :] = [34, 139, 34]
    
    # Objects
    cv2.rectangle(image, (100, height//4), (200, height//2), (139, 69, 19), -1)
    cv2.circle(image, (400, height//2), 30, (255, 0, 0), -1)
    pts = np.array([[500, height//2], [480, height//3], [520, height//3]], np.int32)
    cv2.fillPoly(image, [pts], (0, 100, 0))
    
    return image


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Panoptic Segmentation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process an image file
  python cli.py --input image.jpg --output result.jpg
  
  # Use synthetic image
  python cli.py --synthetic --output synthetic_result.jpg
  
  # Adjust confidence threshold
  python cli.py --input image.jpg --confidence 0.7 --output result.jpg
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input", "-i",
        type=str,
        help="Path to input image file"
    )
    input_group.add_argument(
        "--synthetic", "-s",
        action="store_true",
        help="Use synthetic test image"
    )
    
    # Output options
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Path to save output image (default: display only)"
    )
    
    # Model options
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.5,
        help="Confidence threshold (default: 0.5)"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml",
        help="Model name to use"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device to use for inference"
    )
    
    # Other options
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show segmentation statistics"
    )
    
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display the result image"
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        config = Config()
        
        # Initialize model
        print("Loading panoptic segmentation model...")
        model = PanopticSegmentationModel(
            model_name=args.model,
            confidence_threshold=args.confidence,
            device=args.device if args.device != "auto" else None
        )
        
        # Prepare input image
        if args.synthetic:
            print("Creating synthetic test image...")
            image = create_synthetic_image()
            input_name = "synthetic"
        else:
            if not Path(args.input).exists():
                print(f"Error: Input file not found: {args.input}")
                sys.exit(1)
            
            print(f"Loading image: {args.input}")
            image = cv2.imread(args.input)
            if image is None:
                print(f"Error: Could not load image: {args.input}")
                sys.exit(1)
            
            input_name = Path(args.input).stem
        
        # Run inference
        print("Running panoptic segmentation...")
        results = model.predict(image)
        
        # Get statistics
        if args.stats:
            stats = model.get_segmentation_stats(results)
            print(f"\nSegmentation Statistics:")
            print(f"  Total segments: {stats['total_segments']}")
            print(f"  Instances: {stats['instances']}")
            print(f"  Stuff regions: {stats['stuff_regions']}")
            print(f"  Image shape: {stats['image_shape']}")
        
        # Visualize results
        print("Generating visualization...")
        result_image = model.visualize(
            image, 
            results, 
            save_path=args.output,
            show=not args.no_display
        )
        
        if args.output:
            print(f"Result saved to: {args.output}")
        
        print("Panoptic segmentation completed successfully!")
        
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
