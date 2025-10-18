"""
Streamlit web application for panoptic segmentation demo.
"""

import os
import tempfile
from pathlib import Path
from typing import Optional

import streamlit as st
import numpy as np
import cv2
from PIL import Image

from panoptic_segmentation import PanopticSegmentationModel
from config import Config


def setup_page() -> None:
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Panoptic Segmentation Demo",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def load_model() -> PanopticSegmentationModel:
    """Load the panoptic segmentation model."""
    if 'model' not in st.session_state:
        with st.spinner("Loading panoptic segmentation model..."):
            config = Config()
            st.session_state.model = PanopticSegmentationModel(
                model_name=config.model_name,
                confidence_threshold=config.confidence_threshold,
                device=config.device if config.device != 'auto' else None
            )
    return st.session_state.model


def create_synthetic_image() -> np.ndarray:
    """Create a synthetic test image."""
    # Create a simple synthetic scene
    height, width = 480, 640
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Sky (blue)
    image[:height//3, :] = [135, 206, 235]
    
    # Ground (green)
    image[height//3:, :] = [34, 139, 34]
    
    # Add objects
    cv2.rectangle(image, (100, height//4), (200, height//2), (139, 69, 19), -1)  # Building
    cv2.circle(image, (400, height//2), 30, (255, 0, 0), -1)  # Ball
    pts = np.array([[500, height//2], [480, height//3], [520, height//3]], np.int32)
    cv2.fillPoly(image, [pts], (0, 100, 0))  # Tree
    
    return image


def main() -> None:
    """Main Streamlit application."""
    setup_page()
    
    st.title("🎯 Panoptic Segmentation Demo")
    st.markdown("""
    This demo showcases panoptic segmentation using Detectron2. 
    Panoptic segmentation combines semantic and instance segmentation to assign 
    every pixel a class label and distinguish between different instances of objects.
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Minimum confidence threshold for instance detection"
    )
    
    show_stats = st.sidebar.checkbox("Show Segmentation Statistics", value=True)
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Input Image")
        
        # Image input options
        input_option = st.radio(
            "Choose input method:",
            ["Upload Image", "Use Synthetic Image"],
            horizontal=True
        )
        
        image = None
        
        if input_option == "Upload Image":
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
                help="Upload an image to perform panoptic segmentation"
            )
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                image = np.array(image)
                st.image(image, caption="Uploaded Image", use_column_width=True)
        
        else:  # Synthetic image
            if st.button("Generate Synthetic Image"):
                image = create_synthetic_image()
                st.image(image, caption="Synthetic Test Image", use_column_width=True)
    
    with col2:
        st.header("Panoptic Segmentation Result")
        
        if image is not None:
            if st.button("Run Panoptic Segmentation", type="primary"):
                try:
                    # Load model
                    model = load_model()
                    
                    # Update confidence threshold if changed
                    if hasattr(model, 'confidence_threshold'):
                        model.confidence_threshold = confidence_threshold
                        model._setup_model()  # Reinitialize with new threshold
                    
                    with st.spinner("Running panoptic segmentation..."):
                        # Run inference
                        results = model.predict(image)
                        
                        # Get statistics
                        stats = model.get_segmentation_stats(results)
                        
                        # Visualize results
                        result_image = model.visualize(image, results, show=False)
                        
                        # Display result
                        st.image(result_image, caption="Panoptic Segmentation Result", use_column_width=True)
                        
                        # Show statistics
                        if show_stats:
                            st.subheader("Segmentation Statistics")
                            
                            col_stats1, col_stats2, col_stats3 = st.columns(3)
                            
                            with col_stats1:
                                st.metric("Total Segments", stats['total_segments'])
                            
                            with col_stats2:
                                st.metric("Instances", stats['instances'])
                            
                            with col_stats3:
                                st.metric("Stuff Regions", stats['stuff_regions'])
                            
                            # Detailed segments info
                            if stats['segments_info']:
                                st.subheader("Detected Objects")
                                for i, seg_info in enumerate(stats['segments_info']):
                                    category = seg_info.get('category_id', 'Unknown')
                                    is_thing = seg_info.get('isthing', False)
                                    object_type = "Instance" if is_thing else "Stuff"
                                    
                                    st.write(f"**Segment {i+1}**: Category {category} ({object_type})")
                
                except Exception as e:
                    st.error(f"Error during segmentation: {str(e)}")
                    st.exception(e)
        
        else:
            st.info("Please upload an image or generate a synthetic image to see results.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **About Panoptic Segmentation:**
    - **Semantic Segmentation**: Assigns class labels to every pixel
    - **Instance Segmentation**: Distinguishes between different instances of the same class
    - **Panoptic Segmentation**: Combines both approaches for complete scene understanding
    
    This implementation uses Detectron2 with a ResNet-101 FPN backbone trained on COCO dataset.
    """)


if __name__ == "__main__":
    main()
