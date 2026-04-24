from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from xml.etree import ElementTree as ET


@dataclass(frozen=True)
class VocBBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def clip(self, width: int, height: int) -> "VocBBox":
        xmin = max(0, min(self.xmin, width - 1))
        ymin = max(0, min(self.ymin, height - 1))
        xmax = max(0, min(self.xmax, width - 1))
        ymax = max(0, min(self.ymax, height - 1))
        return VocBBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)

    def to_xyxy_exclusive(self) -> Tuple[int, int, int, int]:
        # Pascal VOC bndbox coordinates are typically inclusive.
        return self.xmin, self.ymin, self.xmax + 1, self.ymax + 1


@dataclass(frozen=True)
class VocObject:
    name: str
    bbox: VocBBox


@dataclass(frozen=True)
class VocAnnotation:
    filename: str
    width: int
    height: int
    objects: Tuple[VocObject, ...]


def _get_text(node: Optional[ET.Element], default: str = "") -> str:
    if node is None or node.text is None:
        return default
    return node.text.strip()


def parse_voc_xml(xml_path: Path) -> VocAnnotation:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = _get_text(root.find("filename"))
    size = root.find("size")
    width = int(_get_text(size.find("width") if size is not None else None, "0"))
    height = int(_get_text(size.find("height") if size is not None else None, "0"))

    objects: List[VocObject] = []
    for obj in root.findall("object"):
        name = _get_text(obj.find("name"))
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = int(_get_text(bnd.find("xmin"), "0"))
        ymin = int(_get_text(bnd.find("ymin"), "0"))
        xmax = int(_get_text(bnd.find("xmax"), "0"))
        ymax = int(_get_text(bnd.find("ymax"), "0"))
        objects.append(VocObject(name=name, bbox=VocBBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)))

    return VocAnnotation(filename=filename, width=width, height=height, objects=tuple(objects))


def find_image_for_annotation(xml_path: Path) -> Path:
    ann = parse_voc_xml(xml_path)
    if ann.filename:
        candidate = xml_path.with_name(ann.filename)
        if candidate.exists():
            return candidate

    # Fallback: same stem, any common extension
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        candidate = xml_path.with_suffix(ext)
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not find image for annotation: {xml_path}")


def iter_voc_split_dir(split_dir: Path) -> Iterable[Tuple[Path, Path, VocAnnotation]]:
    for xml_path in sorted(split_dir.glob("*.xml")):
        ann = parse_voc_xml(xml_path)
        img_path = find_image_for_annotation(xml_path)
        yield img_path, xml_path, ann


def dumps_boxes_json(ann: VocAnnotation) -> str:
    boxes = [list(obj.bbox.to_xyxy_exclusive()) for obj in ann.objects]
    labels = [obj.name for obj in ann.objects]
    return json.dumps({"boxes": boxes, "labels": labels})
