"""Data model classes for the Dimension Annotation Tool.

Provides dataclasses for structured representation of depth analysis results,
individual annotations, and complete annotation plans. All coordinate fields
use fractional values in the [0.0, 1.0] range relative to image dimensions.
"""

from dataclasses import dataclass, field


@dataclass
class DepthResult:
    """Result from the dedicated Depth Agent Gemini Vision call.

    Contains fractional coordinates for the D (depth) line placement,
    along with reasoning and classification metadata.
    """

    x1: float  # 0.0-1.0 fractional coordinate
    y1: float
    x2: float
    y2: float
    reasoning: str
    perspective_angle: str
    product_type: str  # "table_storage_bench" or "upholstered_seating"

    def clamp_coordinates(self) -> "DepthResult":
        """Clamp all coordinate fields to [0.0, 1.0] range.

        Returns self for method chaining.
        """
        self.x1 = max(0.0, min(1.0, self.x1))
        self.y1 = max(0.0, min(1.0, self.y1))
        self.x2 = max(0.0, min(1.0, self.x2))
        self.y2 = max(0.0, min(1.0, self.y2))
        return self


@dataclass
class Annotation:
    """A single dimension annotation with line and label placement.

    All coordinate fields are fractional values in [0.0, 1.0].
    """

    dimension_key: str  # W, H, D, SH, DIA, ID
    x1: float  # Line start x (fractional)
    y1: float  # Line start y (fractional)
    x2: float  # Line end x (fractional)
    y2: float  # Line end y (fractional)
    label: str  # Display text, e.g. '47.2"W'
    label_x: float  # Label position x (fractional)
    label_y: float  # Label position y (fractional)
    label_anchor: str  # "top", "bottom", "left", "right", "center"

    def clamp_coordinates(self) -> "Annotation":
        """Clamp all coordinate fields to [0.0, 1.0] range.

        Returns self for method chaining.
        """
        self.x1 = max(0.0, min(1.0, self.x1))
        self.y1 = max(0.0, min(1.0, self.y1))
        self.x2 = max(0.0, min(1.0, self.x2))
        self.y2 = max(0.0, min(1.0, self.y2))
        self.label_x = max(0.0, min(1.0, self.label_x))
        self.label_y = max(0.0, min(1.0, self.label_y))
        return self


@dataclass
class AnnotationPlan:
    """Complete annotation plan for a product image.

    Contains all annotations along with metadata about the product
    subcategory and image dimensions.
    """

    annotations: list[Annotation] = field(default_factory=list)
    subcategory: str = ""
    image_width: int = 0
    image_height: int = 0

    def clamp_coordinates(self) -> "AnnotationPlan":
        """Clamp all annotation coordinates to [0.0, 1.0] range.

        Returns self for method chaining.
        """
        for annotation in self.annotations:
            annotation.clamp_coordinates()
        return self
