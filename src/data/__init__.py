"""Data utilities for splits and datasets.

Includes helpers for:
- OCR training manifests (CSV with images/labels)
- Pascal VOC detection annotations (Dataset 4)
"""

from .voc import VocAnnotation, VocBBox, VocObject, iter_voc_split_dir, parse_voc_xml

__all__ = [
	"VocAnnotation",
	"VocBBox",
	"VocObject",
	"iter_voc_split_dir",
	"parse_voc_xml",
]
