"""
Unit tests untuk module data_loader.
Menjamin reproducibility dan catch errors early.
"""
import pytest
import pandas as pd
from pathlib import Path
from src.data_loader import load_yolo_annotations, load_coco_annotations, validate_bbox


class TestLoadYOLOAnnotations:
    """Test cases untuk fungsi load_yolo_annotations."""
    
    def test_returns_dataframe(self, sample_yolo_dataset):
        """Fungsi harus return pandas DataFrame."""
        df = load_yolo_annotations(sample_yolo_dataset, split='train')
        assert isinstance(df, pd.DataFrame)
    
    def test_required_columns_present(self, sample_yolo_dataset):
        """DataFrame harus memiliki kolom-kolom esensial."""
        df = load_yolo_annotations(sample_yolo_dataset, split='train')
        required_cols = ['image_path', 'class_id', 'class_name', 'bbox_x_center']
        for col in required_cols:
            assert col in df.columns, f"Missing column: {col}"
    
    def test_bbox_normalized_range(self, sample_yolo_dataset):
        """Nilai bbox normalized harus dalam range [0, 1]."""
        df = load_yolo_annotations(sample_yolo_dataset, split='train')
        bbox_cols = ['bbox_x_center', 'bbox_y_center', 'bbox_width', 'bbox_height']
        
        for col in bbox_cols:
            if col in df.columns and df[col].notna().any():
                assert (df[col].dropna() >= 0).all(), f"{col} has negative values"
                assert (df[col].dropna() <= 1).all(), f"{col} has values > 1"


class TestValidateBbox:
    """Test cases untuk helper function validate_bbox."""
    
    def test_valid_bbox(self):
        """Bbox dengan nilai valid harus return True."""
        row = pd.Series({
            'bbox_x_center': 0.5,
            'bbox_y_center': 0.5,
            'bbox_width': 0.2,
            'bbox_height': 0.3
        })
        assert validate_bbox(row) == True
    
    def test_invalid_bbox_out_of_range(self):
        """Bbox dengan nilai di luar [0,1] harus return False."""
        row = pd.Series({
            'bbox_x_center': 1.5,  # Invalid
            'bbox_y_center': 0.5,
            'bbox_width': 0.2,
            'bbox_height': 0.3
        })
        assert validate_bbox(row) == False
    
    def test_handle_nan_values(self):
        """Fungsi harus handle NaN values dengan graceful."""
        row = pd.Series({
            'bbox_x_center': None,
            'bbox_y_center': 0.5,
            'bbox_width': 0.2,
            'bbox_height': 0.3
        })
        # Should not raise error, return True for non-NaN coords
        result = validate_bbox(row)
        assert isinstance(result, bool)


# Fixtures untuk testing
@pytest.fixture
def sample_yolo_dataset(tmp_path):
    """Create minimal YOLO dataset structure untuk testing."""
    dataset_dir = tmp_path / "test_dataset"
    
    # Create directory structure
    for split in ['train', 'valid', 'test']:
        (dataset_dir / split / 'images').mkdir(parents=True)
        (dataset_dir / split / 'labels').mkdir(parents=True)
    
    # Create dummy data.yaml
    yaml_content = """
names:
  0: person
  1: fall
train: ../train/images
val: ../valid/images
test: ../test/images
"""
    (dataset_dir / 'data.yaml').write_text(yaml_content)
    
    # Create dummy image and label
    import numpy as np
    from PIL import Image
    
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img_path = dataset_dir / 'train' / 'images' / 'test.jpg'
    Image.fromarray(img).save(img_path)
    
    label_content = "0 0.5 0.5 0.2 0.3\n1 0.3 0.7 0.15 0.25"
    label_path = dataset_dir / 'train' / 'labels' / 'test.txt'
    label_path.write_text(label_content)
    
    return dataset_dir