from dataclasses import dataclass, field


@dataclass
class ParsedElement:
    page: int  # 1-based
    element_type: str  # text | table | caption | figure
    text: str
    bbox: list[float] | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class ParsedDoc:
    num_pages: int
    elements: list[ParsedElement]
    ocr_pages: int = 0

    @property
    def has_tables(self) -> bool:
        return any(e.element_type == "table" for e in self.elements)

    @property
    def has_charts(self) -> bool:
        return any(e.element_type == "figure" for e in self.elements)

    @property
    def is_scanned(self) -> bool:
        return self.num_pages > 0 and self.ocr_pages / self.num_pages > 0.5
