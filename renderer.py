# Dimension Annotation Tool - PIL/Pillow image rendering
"""Renderer module for drawing dimension annotations on product images.

Handles coordinate conversion from fractional to pixel space, canvas padding
expansion, clean line drawing, and text label placement with anchor alignment.
"""

import io
import logging

from PIL import Image, ImageDraw, ImageFont

from models import Annotation, AnnotationPlan

logger = logging.getLogger(__name__)

# Constants
LINE_COLOR = "#000000"
LINE_WIDTH = 2
LABEL_FONT_SIZE = 16
PADDING_MARGIN = 80
MAX_IMAGE_DIMENSION = 4000
JPEG_QUALITY = 95


class AnnotationRenderer:
    """Draws dimension lines and labels onto product images."""

    def __init__(self) -> None:
        """Initialize the renderer with font configuration."""
        self._font = self._load_font()

    def _load_font(self) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        """Load a TrueType font, falling back to PIL default if not found."""
        try:
            font = ImageFont.truetype("arial.ttf", LABEL_FONT_SIZE)
            return font
        except (OSError, IOError):
            pass

        try:
            font = ImageFont.truetype("DejaVuSans.ttf", LABEL_FONT_SIZE)
            return font
        except (OSError, IOError):
            pass

        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", LABEL_FONT_SIZE)
            return font
        except (OSError, IOError):
            pass

        logger.warning("Custom font not found, falling back to PIL default font")
        return ImageFont.load_default()

    def annotate_image(
        self,
        image_bytes: bytes,
        annotation_plan: AnnotationPlan,
    ) -> bytes:
        """Draw annotations onto image, return JPEG bytes.

        - Resizes images over 4000px on longest side
        - Adds padding if annotations fall outside frame
        - Draws clean straight lines (no arrows, no tick marks)
        - Places labels at specified anchor positions
        """
        # Open image from bytes
        image = Image.open(io.BytesIO(image_bytes))

        # Convert to RGB if necessary (JPEG doesn't support RGBA/P modes)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Resize if image exceeds max dimension
        image = self._resize_if_needed(image)

        width, height = image.size

        # Calculate required padding based on annotation positions
        padding = self._calculate_padding((width, height), annotation_plan.annotations)
        top_pad, right_pad, bottom_pad, left_pad = padding

        # Expand canvas with white padding if needed
        if any(p > 0 for p in padding):
            new_width = width + left_pad + right_pad
            new_height = height + top_pad + bottom_pad
            new_image = Image.new("RGB", (new_width, new_height), (255, 255, 255))
            new_image.paste(image, (left_pad, top_pad))
            image = new_image
            width, height = image.size

        # Create drawing context
        draw = ImageDraw.Draw(image)

        # Draw each annotation
        for annotation in annotation_plan.annotations:
            # Convert fractional coordinates to pixel coordinates
            # Fractional coords are relative to original image size (before padding)
            orig_w = width - left_pad - right_pad
            orig_h = height - top_pad - bottom_pad
            px1 = int(annotation.x1 * orig_w) + left_pad
            py1 = int(annotation.y1 * orig_h) + top_pad
            px2 = int(annotation.x2 * orig_w) + left_pad
            py2 = int(annotation.y2 * orig_h) + top_pad

            # Draw the dimension line
            self._draw_line(draw, image, px1, py1, px2, py2)

            # Convert label position to pixels
            label_x = int(annotation.label_x * orig_w) + left_pad
            label_y = int(annotation.label_y * orig_h) + top_pad

            # Draw the label
            self._draw_label(draw, annotation.label, label_x, label_y, annotation.label_anchor)

        # Return as JPEG bytes
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=JPEG_QUALITY)
        return output.getvalue()

    def _resize_if_needed(self, image: Image.Image) -> Image.Image:
        """Resize image proportionally if longest side exceeds MAX_IMAGE_DIMENSION."""
        width, height = image.size
        longest_side = max(width, height)

        if longest_side > MAX_IMAGE_DIMENSION:
            scale = MAX_IMAGE_DIMENSION / longest_side
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = image.resize((new_width, new_height), Image.LANCZOS)
            logger.info(
                "Resized image from %dx%d to %dx%d",
                width, height, new_width, new_height,
            )

        return image

    def _calculate_padding(
        self,
        image_size: tuple[int, int],
        annotations: list[Annotation],
    ) -> tuple[int, int, int, int]:
        """Determine required padding (top, right, bottom, left).

        Always adds padding to accommodate annotations and their labels near edges.
        Uses a generous threshold to ensure text labels are never clipped.
        """
        if not annotations:
            return (0, 0, 0, 0)

        width, height = image_size
        top_pad = 0
        right_pad = 0
        bottom_pad = 0
        left_pad = 0

        # Threshold: if any coordinate is within 12% of an edge, add padding
        edge_threshold_x = 0.12
        edge_threshold_y = 0.10

        for annotation in annotations:
            # Check all coordinate points for this annotation
            x_coords = [annotation.x1, annotation.x2, annotation.label_x]
            y_coords = [annotation.y1, annotation.y2, annotation.label_y]

            for x in x_coords:
                if x < 0:
                    left_pad = max(left_pad, PADDING_MARGIN)
                elif x > 1.0:
                    right_pad = max(right_pad, PADDING_MARGIN)
                elif x < edge_threshold_x:
                    left_pad = max(left_pad, PADDING_MARGIN)
                elif x > 1.0 - edge_threshold_x:
                    right_pad = max(right_pad, PADDING_MARGIN)

            for y in y_coords:
                if y < 0:
                    top_pad = max(top_pad, PADDING_MARGIN)
                elif y > 1.0:
                    bottom_pad = max(bottom_pad, PADDING_MARGIN)
                elif y < edge_threshold_y:
                    top_pad = max(top_pad, PADDING_MARGIN)
                elif y > 1.0 - edge_threshold_y:
                    bottom_pad = max(bottom_pad, PADDING_MARGIN)

        return (top_pad, right_pad, bottom_pad, left_pad)

    def _draw_line(
        self,
        draw: ImageDraw.Draw,
        image: Image.Image,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> None:
        """Draw a clean anti-aliased straight line.

        For diagonal lines, draws on a temporary 2x image and composites
        back for smooth anti-aliased appearance.
        """
        if x1 == x2 or y1 == y2:
            # Horizontal/vertical — no AA needed
            draw.line([(x1, y1), (x2, y2)], fill=LINE_COLOR, width=LINE_WIDTH)
        else:
            # Diagonal — draw at 2x on a transparent layer, then downscale for AA
            margin = 4
            min_x = max(0, min(x1, x2) - margin)
            min_y = max(0, min(y1, y2) - margin)
            max_x = max(x1, x2) + margin
            max_y = max(y1, y2) + margin
            w = max_x - min_x
            h = max_y - min_y

            if w > 0 and h > 0:
                # Create 2x oversampled patch
                patch = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
                patch_draw = ImageDraw.Draw(patch)
                lx1 = (x1 - min_x) * 2
                ly1 = (y1 - min_y) * 2
                lx2 = (x2 - min_x) * 2
                ly2 = (y2 - min_y) * 2
                patch_draw.line([(lx1, ly1), (lx2, ly2)], fill=(0, 0, 0, 255), width=LINE_WIDTH * 2)
                # Downscale with LANCZOS for anti-aliasing
                patch = patch.resize((w, h), Image.LANCZOS)
                # Composite onto the main image
                image.paste(Image.alpha_composite(
                    Image.new("RGBA", (w, h), (0, 0, 0, 0)),
                    patch
                ), (min_x, min_y), patch)
            else:
                draw.line([(x1, y1), (x2, y2)], fill=LINE_COLOR, width=LINE_WIDTH)

    def _draw_label(
        self,
        draw: ImageDraw.Draw,
        text: str,
        x: int,
        y: int,
        anchor: str,
    ) -> None:
        """Draw text label at the specified position with anchor alignment.

        Anchor determines how the text is positioned relative to (x, y):
        - "top": text is centered horizontally, placed below the point
        - "bottom": text is centered horizontally, placed above the point
        - "left": text is placed to the right of the point, vertically centered
        - "right": text is placed to the left of the point, vertically centered
        - "center": text is centered both horizontally and vertically on the point
        """
        # Get text bounding box for size calculation
        bbox = draw.textbbox((0, 0), text, font=self._font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # Calculate position based on anchor
        if anchor == "top":
            # Text below the anchor point, centered horizontally
            tx = x - text_width // 2
            ty = y
        elif anchor == "bottom":
            # Text above the anchor point, centered horizontally
            tx = x - text_width // 2
            ty = y - text_height
        elif anchor == "left":
            # Text to the right of the anchor point, vertically centered
            tx = x
            ty = y - text_height // 2
        elif anchor == "right":
            # Text to the left of the anchor point, vertically centered
            tx = x - text_width
            ty = y - text_height // 2
        else:  # "center" or default
            # Text centered on the anchor point
            tx = x - text_width // 2
            ty = y - text_height // 2

        draw.text((tx, ty), text, fill=LINE_COLOR, font=self._font)
