"""
Configuration management for panoptic segmentation project.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """Configuration manager for the panoptic segmentation project."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path is None:
            config_path = Path(__file__).parent / "config.yaml"
        
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load_config()
    
    def load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as file:
                self._config = yaml.safe_load(file) or {}
        except FileNotFoundError:
            print(f"Config file not found: {self.config_path}")
            self._config = {}
        except yaml.YAMLError as e:
            print(f"Error parsing config file: {e}")
            self._config = {}
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'model.name')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'model.name')
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save_config(self) -> None:
        """Save current configuration to file."""
        with open(self.config_path, 'w') as file:
            yaml.dump(self._config, file, default_flow_style=False)
    
    @property
    def model_name(self) -> str:
        """Get model name from config."""
        return self.get('model.name', 'COCO-PanopticSegmentation/panoptic_fpn_R_101_3x.yaml')
    
    @property
    def confidence_threshold(self) -> float:
        """Get confidence threshold from config."""
        return self.get('model.confidence_threshold', 0.5)
    
    @property
    def device(self) -> str:
        """Get device from config."""
        return self.get('model.device', 'auto')
    
    @property
    def input_dir(self) -> str:
        """Get input directory from config."""
        return self.get('data.input_dir', 'data/input')
    
    @property
    def output_dir(self) -> str:
        """Get output directory from config."""
        return self.get('data.output_dir', 'data/output')
