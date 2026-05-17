"""
Module untuk data cleaning dan validation.
"""
import pandas as pd
import numpy as np
from typing import Tuple


class DataCleaner:
    """
    Pipeline cleaning untuk dataset SafeWatch.
    Menerapkan aturan cleaning yang terdokumentasi dan reversible.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.cleaning_log = []
    
    def remove_missing_images(self) -> 'DataCleaner':
        """Hapus anotasi yang merujuk ke gambar yang tidak ada/corrupt."""
        before = len(self.df)
        self.df = self.df[self.df['img_exists'] == True].copy()
        removed = before - len(self.df)
        
        self.cleaning_log.append({
            "step": "remove_missing_images",
            "removed": removed,
            "remaining": len(self.df)
        })
        print(f"🗑️ Dihapus {removed} anotasi dengan missing/corrupt images")
        return self
    
    def handle_background_images(self, strategy: str = "flag") -> 'DataCleaner':
        """
        Handle gambar tanpa objek (empty annotations).
        
        Parameters
        ----------
        strategy : str
            - "flag": Tandai dengan kolom is_background (default)
            - "remove": Hapus dari dataset
            - "keep": Biarkan tanpa flag
        """
        if strategy == "flag":
            self.df['is_background'] = self.df['class_name'] == 'background'
            flagged = self.df['is_background'].sum()
            self.cleaning_log.append({
                "step": "flag_background_images",
                "flagged": int(flagged),
                "strategy": "flag"
            })
            print(f"🏷️ Ditandai {flagged} background images")
        
        elif strategy == "remove":
            before = len(self.df)
            self.df = self.df[self.df['class_name'] != 'background'].copy()
            removed = before - len(self.df)
            self.cleaning_log.append({
                "step": "remove_background_images",
                "removed": removed,
                "strategy": "remove"
            })
            print(f"🗑️ Dihapus {removed} background images")
        
        return self
    
    def remove_duplicates(self) -> 'DataCleaner':
        """Hapus duplikasi anotasi berdasarkan image + bbox exact match."""
        before = len(self.df)
        self.df = self.df.drop_duplicates(
            subset=['image_path', 'class_id', 'bbox_x_center', 'bbox_y_center', 'bbox_width', 'bbox_height'],
            keep='first'
        ).copy()
        removed = before - len(self.df)
        
        self.cleaning_log.append({
            "step": "remove_duplicates",
            "removed": removed,
            "remaining": len(self.df)
        })
        print(f"🗑️ Dihapus {removed} duplicate annotations")
        return self
    
    def normalize_to_pixels(self) -> 'DataCleaner':
        """Konversi bbox normalized [0-1] ke pixel coordinates."""
        self.df['bbox_x_px'] = self.df['bbox_x_center'] * self.df['img_width']
        self.df['bbox_y_px'] = self.df['bbox_y_center'] * self.df['img_height']
        self.df['bbox_w_px'] = self.df['bbox_width'] * self.df['img_width']
        self.df['bbox_h_px'] = self.df['bbox_height'] * self.df['img_height']
        self.df['bbox_area_px'] = self.df['bbox_w_px'] * self.df['bbox_h_px']
        self.df['bbox_area_norm'] = self.df['bbox_width'] * self.df['bbox_height']
        
        self.cleaning_log.append({
            "step": "normalize_to_pixels",
            "new_columns": ["bbox_x_px", "bbox_y_px", "bbox_w_px", "bbox_h_px", "bbox_area_px", "bbox_area_norm"]
        })
        print("📐 Converted bbox coordinates to pixels")
        return self
    
    def flag_outliers(
        self, 
        tiny_threshold: float = 10,  # pixels
        giant_threshold: float = 0.9,  # normalized
        minority_ratio: float = 0.3
    ) -> 'DataCleaner':
        """
        Flag potential outliers untuk review manual.
        
        Parameters
        ----------
        tiny_threshold : float
            Bbox dengan width/height < nilai ini akan diflag sebagai 'tiny'
        giant_threshold : float
            Bbox dengan width/height > nilai ini akan diflag sebagai 'giant'
        minority_ratio : float
            Kelas dengan frekuensi < median * ratio akan diflag sebagai 'minority'
        """
        # Tiny objects (potential noise)
        self.df['is_tiny'] = (self.df['bbox_w_px'] < tiny_threshold) | (self.df['bbox_h_px'] < tiny_threshold)
        
        # Giant objects (potential annotation error)
        self.df['is_giant'] = (self.df['bbox_width'] > giant_threshold) | (self.df['bbox_height'] > giant_threshold)
        
        # Aspect ratio extremes
        self.df['aspect_ratio'] = self.df['bbox_w_px'] / (self.df['bbox_h_px'] + 1e-6)
        self.df['is_extreme_aspect'] = (self.df['aspect_ratio'] < 0.1) | (self.df['aspect_ratio'] > 10)
        
        # Minority classes
        class_counts = self.df[self.df['class_name'] != 'background']['class_name'].value_counts()
        if len(class_counts) > 0:
            median_count = class_counts.median()
            threshold = median_count * minority_ratio
            self.df['is_minority'] = self.df['class_name'].map(
                lambda x: class_counts.get(x, 0) < threshold if x != 'background' else False
            )
        else:
            self.df['is_minority'] = False
        
        # Log summary
        summary = {
            "step": "flag_outliers",
            "tiny_count": int(self.df['is_tiny'].sum()),
            "giant_count": int(self.df['is_giant'].sum()),
            "extreme_aspect_count": int(self.df['is_extreme_aspect'].sum()),
            "minority_class_count": int(self.df['is_minority'].sum()) if 'is_minority' in self.df.columns else 0
        }
        self.cleaning_log.append(summary)
        
        print(f"🚩 Outliers flagged: tiny={summary['tiny_count']}, giant={summary['giant_count']}, extreme_aspect={summary['extreme_aspect_count']}")
        return self
    
    def get_cleaned_data(self, exclude_flags: list = None) -> pd.DataFrame:
        """
        Return cleaned DataFrame, opsional mengecualikan flagged rows.
        
        Parameters
        ----------
        exclude_flags : list, optional
            List kolom flag yang ingin diexclude (misal: ['is_tiny', 'is_giant'])
        """
        result = self.df.copy()
        
        if exclude_flags:
            for flag in exclude_flags:
                if flag in result.columns:
                    result = result[result[flag] == False]
                    print(f"🗑️ Excluded rows with {flag}=True")
        
        return result
    
    def get_cleaning_report(self) -> dict:
        """Return summary log dari semua langkah cleaning."""
        return {
            "initial_rows": self.cleaning_log[0].get('remaining', len(self.df)) if self.cleaning_log else len(self.df),
            "final_rows": len(self.df),
            "steps": self.cleaning_log,
            "columns": list(self.df.columns)
        }


# Helper functions standalone
def validate_bbox(row: pd.Series) -> bool:
    """Validasi nilai bbox dalam range yang valid [0, 1] untuk normalized coords."""
    coords = ['bbox_x_center', 'bbox_y_center', 'bbox_width', 'bbox_height']
    for col in coords:
        if pd.isna(row.get(col)):
            continue
        if not (0 <= row[col] <= 1):
            return False
    return True


def flag_outliers_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fungsi standalone untuk flag outliers (tanpa class).
    Berguna untuk quick assessment.
    """
    df = df.copy()
    
    if 'bbox_w_px' not in df.columns:
        df['bbox_w_px'] = df['bbox_width'] * df['img_width']
        df['bbox_h_px'] = df['bbox_height'] * df['img_height']
    
    df['is_tiny'] = (df['bbox_w_px'] < 10) | (df['bbox_h_px'] < 10)
    df['is_giant'] = (df['bbox_width'] > 0.9) | (df['bbox_height'] > 0.9)
    df['aspect_ratio'] = df['bbox_w_px'] / (df['bbox_h_px'] + 1e-6)
    df['is_extreme_aspect'] = (df['aspect_ratio'] < 0.1) | (df['aspect_ratio'] > 10)
    
    return df
