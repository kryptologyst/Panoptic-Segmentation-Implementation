#!/usr/bin/env python3
"""
Example script demonstrating panoptic segmentation usage.
"""

import sys
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

from panoptic_segmentation import PanopticSegmentationModel, create_synthetic_image
from config import Config


def main():
    """Demonstrate panoptic segmentation capabilities."""
    print("🎯 Panoptic Segmentation Demo")
    print("=" * 40)
    
    # Load configuration
    config = Config()
    print(f"📋 Configuration loaded from: {config.config_path}")
    
    # Initialize model
    print("\n🔄 Initializing panoptic segmentation model...")
    model = PanopticSegmentationModel(
        model_name=config.model_name,
        confidence_threshold=config.confidence_threshold,
        device=config.device if config.device != 'auto' else None
    )
    print(f"✅ Model loaded successfully on device: {model.device}")
    
    # Create synthetic test image
    print("\n🖼️  Creating synthetic test image...")
    synthetic_image = create_synthetic_image(width=640, height=480)
    
    # Save synthetic image
    input_path = Path("data/input/synthetic_demo.jpg")
    input_path.parent.mkdir(parents=True, exist_ok=True)
    
    import cv2
    cv2.imwrite(str(input_path), synthetic_image)
    print(f"💾 Synthetic image saved to: {input_path}")
    
    # Run panoptic segmentation
    print("\n🔍 Running panoptic segmentation...")
    results = model.predict(synthetic_image)
    
    # Get segmentation statistics
    print("\n📊 Segmentation Statistics:")
    stats = model.get_segmentation_stats(results)
    
    print(f"  • Total segments: {stats['total_segments']}")
    print(f"  • Instances: {stats['instances']}")
    print(f"  • Stuff regions: {stats['stuff_regions']}")
    print(f"  • Image shape: {stats['image_shape']}")
    
    # Visualize results
    print("\n🎨 Generating visualization...")
    output_path = Path("data/output/demo_result.jpg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    result_image = model.visualize(
        synthetic_image, 
        results, 
        save_path=str(output_path),
        show=False
    )
    
    print(f"💾 Result saved to: {output_path}")
    
    # Display detailed segment information
    if stats['segments_info']:
        print("\n🔍 Detected Segments:")
        for i, seg_info in enumerate(stats['segments_info']):
            category_id = seg_info.get('category_id', 'Unknown')
            is_thing = seg_info.get('isthing', False)
            object_type = "Instance" if is_thing else "Stuff"
            print(f"  {i+1}. Category {category_id} ({object_type})")
    
    print("\n✅ Demo completed successfully!")
    print("\n🚀 Try these next steps:")
    print("  • CLI: python cli.py --input data/input/synthetic_demo.jpg --output result.jpg")
    print("  • Web: streamlit run web_app/app.py")
    print("  • API: See README.md for Python API examples")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⏹️  Demo interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        sys.exit(1)
