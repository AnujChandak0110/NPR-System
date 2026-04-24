from pathlib import Path

from src.data.voc import parse_voc_xml


def test_parse_voc_xml_parses_objects(tmp_path: Path):
    xml = tmp_path / "sample.xml"
    xml.write_text(
        """
<annotation>
  <filename>image.jpg</filename>
  <size>
    <width>640</width>
    <height>640</height>
    <depth>3</depth>
  </size>
  <object>
    <name>0</name>
    <bndbox>
      <xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>40</ymax>
    </bndbox>
  </object>
  <object>
    <name>0</name>
    <bndbox>
      <xmin>50</xmin><ymin>60</ymin><xmax>70</xmax><ymax>80</ymax>
    </bndbox>
  </object>
</annotation>
        """.strip(),
        encoding="utf-8",
    )

    ann = parse_voc_xml(xml)
    assert ann.filename == "image.jpg"
    assert ann.width == 640
    assert ann.height == 640
    assert len(ann.objects) == 2
    assert ann.objects[0].bbox.xmin == 10
    assert ann.objects[0].bbox.ymax == 40
