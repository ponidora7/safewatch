"""
Utility functions untuk EDA dan visualisasi.
Semua fungsi return matplotlib/plotly figures yang siap di-save atau display.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from typing import Optional, List
import config.paths as cfg


def setup_plotting():
    """Apply consistent styling untuk semua plots."""
    sns.set_style(cfg.PLOT_CONFIG['style'])
    sns.set_palette(cfg.PLOT_CONFIG['palette'])
    plt.rcParams['figure.dpi'] = cfg.PLOT_CONFIG['dpi']
    plt.rcParams['figure.figsize'] = cfg.PLOT_CONFIG['figsize']


def plot_class_distribution(
    df: pd.DataFrame, 
    groupby: str = 'dataset',
    top_n: Optional[int] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot distribusi kelas per dataset atau split.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame yang sudah di-clean (exclude background jika perlu)
    groupby : str
        Kolom untuk grouping: 'dataset' atau 'split'
    top_n : int, optional
        Hanya tampilkan top N kelas per grup
    save_path : str, optional
        Jika diberikan, simpan figure ke file
    """
    setup_plotting()
    
    if 'background' in df['class_name'].values:
        df = df[df['class_name'] != 'background'].copy()
    
    n_unique = df[groupby].nunique()
    fig, axes = plt.subplots(1, n_unique, figsize=(6*n_unique, 5), sharey=True)
    if n_unique == 1:
        axes = [axes]
    
    for ax, group in zip(axes, df[groupby].unique()):
        subset = df[df[groupby] == group]
        order = subset['class_name'].value_counts().iloc[:top_n].index if top_n else None
        
        sns.countplot(data=subset, y='class_name', order=order, ax=ax, palette='viridis')
        ax.set_title(f'{group} (n={len(subset)})')
        ax.set_xlabel('Count')
        ax.set_ylabel('' if ax != axes[0] else 'Class')
        if top_n:
            ax.set_ylabel('')  # Hide duplicate labels
    
    plt.suptitle('Class Distribution per Dataset', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"💾 Plot saved: {save_path}")
    
    return fig


def plot_bbox_area(
    df: pd.DataFrame,
    by: str = 'dataset',
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot distribusi area bounding box (normalized).
    """
    setup_plotting()
    
    if 'bbox_area_norm' not in df.columns:
        df = df.copy()
        df['bbox_area_norm'] = df['bbox_width'] * df['bbox_height']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    sns.histplot(data=df, x='bbox_area_norm', bins=50, kde=True, ax=axes[0], color='steelblue')
    axes[0].set_title('Normalized BBox Area Distribution')
    axes[0].set_xlabel('Area (width × height, normalized)')
    axes[0].axvline(x=0.001, color='red', linestyle='--', label='Tiny threshold (~10px²)')
    axes[0].legend()
    
    # Boxplot by group
    sns.boxplot(data=df, x=by, y='bbox_area_norm', ax=axes[1], palette='coolwarm')
    axes[1].set_title(f'BBox Area by {by.title()}')
    axes[1].set_ylabel('Normalized Area')
    axes[1].tick_params(axis='x', rotation=15)
    
    plt.suptitle('Bounding Box Area Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"💾 Plot saved: {save_path}")
    
    return fig


def plot_spatial_distribution(
    df: pd.DataFrame,
    color_by: str = 'class_name',
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Scatter plot posisi center bbox (normalized coordinates).
    Y-axis inverted untuk match image coordinate system.
    """
    setup_plotting()
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Sample jika data terlalu besar untuk plotting
    if len(df) > 5000:
        df_plot = df.sample(5000, random_state=42)
        print(f"📊 Sampling 5000 dari {len(df)} points untuk plotting")
    else:
        df_plot = df
    
    # Plot per class untuk legend yang jelas
    if color_by in df_plot.columns and df_plot[color_by].nunique() <= 12:
        for cls in df_plot[color_by].unique():
            subset = df_plot[df_plot[color_by] == cls]
            ax.scatter(
                subset['bbox_x_center'], 
                subset['bbox_y_center'],
                alpha=0.3, 
                label=cls, 
                s=10,
                edgecolors='white',
                linewidth=0.3
            )
        ax.legend(fontsize=8, ncol=2, loc='upper right')
    else:
        # Fallback: single color
        ax.scatter(
            df_plot['bbox_x_center'], 
            df_plot['bbox_y_center'],
            alpha=0.3, 
            s=10,
            c='steelblue',
            edgecolors='white',
            linewidth=0.3
        )
    
    ax.set_xlabel('X Center (normalized)')
    ax.set_ylabel('Y Center (normalized)')
    ax.set_title('Spatial Distribution of Detected Objects')
    ax.invert_yaxis()  # Image coordinates: y=0 is top
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"💾 Plot saved: {save_path}")
    
    return fig


def generate_eda_summary(df: pd.DataFrame) -> dict:
    """
    Generate dictionary summary statistik untuk EDA.
    Berguna untuk laporan otomatis.
    """
    df_clean = df[df['class_name'] != 'background'].copy() if 'background' in df['class_name'].values else df.copy()
    
    summary = {
        "total_annotations": len(df),
        "total_images": df['image_path'].nunique(),
        "datasets": df['dataset'].unique().tolist(),
        "splits": df['split'].unique().tolist(),
        "classes": df_clean['class_name'].value_counts().to_dict(),
        "bbox_stats": {
            "area_norm_mean": float(df_clean['bbox_area_norm'].mean()) if 'bbox_area_norm' in df_clean.columns else None,
            "area_norm_median": float(df_clean['bbox_area_norm'].median()) if 'bbox_area_norm' in df_clean.columns else None,
            "aspect_ratio_mean": float(df_clean['aspect_ratio'].mean()) if 'aspect_ratio' in df_clean.columns else None,
        },
        "quality_flags": {
            "missing_images": int((~df['img_exists']).sum()) if 'img_exists' in df.columns else 0,
            "tiny_bboxes": int(df['is_tiny'].sum()) if 'is_tiny' in df.columns else 0,
            "giant_bboxes": int(df['is_giant'].sum()) if 'is_giant' in df.columns else 0,
            "background_images": int(df['is_background'].sum()) if 'is_background' in df.columns else 0,
        }
    }
    
    return summary