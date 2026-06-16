"""Google Gemini Vision API integration for the Dimension Annotation Tool.

Handles all interactions with Google Gemini Vision API (gemini-3.1-flash-image):
- Subcategory identification
- Depth (D) line placement analysis
- Full annotation planning

Includes retry logic for transient failures (timeout, rate limit) and
clear error reporting for auth failures and malformed responses.
"""

import io
import json
import re
import time

from PIL import Image
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from models import DepthResult, Annotation, AnnotationPlan
import subcategory_rules


class GeminiAPIError(Exception):
    """Custom exception for Gemini API failures.

    Attributes:
        message: Human-readable error description.
        error_type: Category of error (timeout, auth, rate_limit, malformed, unknown).
        original_error: The underlying exception, if any.
    """

    def __init__(self, message: str, error_type: str = "unknown", original_error: Exception | None = None):
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.original_error = original_error


class AnnotationAnalyzer:
    """Manages all Gemini Vision API calls for the annotation pipeline.

    Provides three main capabilities:
    1. identify_subcategory — classifies the product in the image
    2. _analyze_depth_placement — dedicated D line analysis (Depth Agent)
    3. plan_annotations — full annotation planning with all context
    """

    # Retry configuration
    _INITIAL_BACKOFF_SECONDS = 1.0
    _BACKOFF_MULTIPLIER = 2.0
    _MAX_RETRIES = 1  # Retry once for transient errors

    def __init__(self, api_key: str):
        """Configure genai with the provided API key and instantiate the model.

        Args:
            api_key: Google API key for Gemini Vision access.

        Raises:
            GeminiAPIError: If the API key is empty or configuration fails.
        """
        if not api_key:
            raise GeminiAPIError(
                "Invalid GOOGLE_API_KEY. Check .env configuration.",
                error_type="auth",
            )
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-3.1-pro-preview")

    def identify_subcategory(self, image_bytes: bytes) -> str:
        """Send image to Gemini Vision and return the Subcategory_Path string.

        Sends the product image to Gemini with a prompt requesting product
        subcategory classification in Category/Subcategory/Type format.

        Args:
            image_bytes: Raw bytes of the product image (JPG or PNG).

        Returns:
            A subcategory path string, e.g. 'Seating/Sofas/Sectional'.

        Raises:
            GeminiAPIError: On API failure (timeout, auth, rate limit, or other errors).
        """
        prompt = (
            "Analyze this furniture product image. Identify the product subcategory "
            "using the format: Category/Subcategory/Type (e.g. Seating/Sofas/Sectional, "
            "Tables/Coffee Tables, Storage/Bookcases). Return ONLY the subcategory path string."
        )

        image_part = {"mime_type": "image/jpeg", "data": image_bytes}

        return self._call_with_retry(
            prompt=prompt,
            image_part=image_part,
            parse_fn=self._parse_subcategory_response,
        )

    def _parse_subcategory_response(self, response) -> str:
        """Parse and clean the subcategory response from Gemini.

        Strips whitespace, removes surrounding quotes, and validates
        the response looks like a path string.

        Args:
            response: The Gemini API response object.

        Returns:
            Cleaned subcategory path string.

        Raises:
            GeminiAPIError: If response is empty or has no text.
        """
        if not response or not response.text:
            raise GeminiAPIError(
                "Gemini returned an empty response for subcategory identification.",
                error_type="malformed",
            )

        text = response.text.strip()
        # Remove surrounding quotes if present
        if (text.startswith('"') and text.endswith('"')) or (
            text.startswith("'") and text.endswith("'")
        ):
            text = text[1:-1].strip()

        # Remove markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first and last lines (the fences)
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines).strip()

        return text

    def _analyze_depth_placement(
        self,
        image_bytes: bytes,
        subcategory: str,
    ) -> DepthResult:
        """Dedicated Depth Agent call. Analyzes 3D perspective and returns
        D line coordinates.

        Builds a prompt with product type classification logic and sends
        the image to Gemini for depth line placement analysis.

        Args:
            image_bytes: Raw bytes of the product image (JPG or PNG).
            subcategory: The product subcategory path string.

        Returns:
            DepthResult with x1, y1, x2, y2, reasoning, perspective_angle.

        Raises:
            GeminiAPIError: On API failure or malformed response.
        """
        prompt = (
            f"Analyze this {subcategory} product image for depth (D) line placement.\n"
            "The D line represents the FRONT-TO-BACK measurement of the product.\n\n"
            "COORDINATE SYSTEM:\n"
            "- All coordinates are FRACTIONAL values between 0.0 and 1.0\n"
            "- (0.0, 0.0) = top-left corner of the image\n"
            "- (1.0, 1.0) = bottom-right corner of the image\n\n"
            "The D line should show the depth (front-to-back distance) of the product.\n"
            "In perspective photos, depth recedes into the image.\n\n"
            "Classify this product:\n"
            "- If table/storage/bench (flat top surface visible): Place D line along the \n"
            "  visible depth edge of the top surface (front-to-back direction)\n"
            "- If upholstered seating (sofa/chair): Place D line along the direction that shows\n"
            "  how deep the product is from front to back\n\n"
            "Requirements:\n"
            "- D line must NOT cross through the middle of the product body\n"
            "- D line should be placed along an outer edge or in nearby whitespace\n"
            "- The line direction must follow the actual perspective recession in THIS image\n"
            "- The line must be long enough to clearly represent the depth measurement\n"
            "- x1,y1 is one end, x2,y2 is the other end\n\n"
            "Return ONLY a JSON object with these exact fields:\n"
            '{"x1": 0.75, "y1": 0.12, "x2": 0.92, "y2": 0.58, '
            '"reasoning": "description of placement logic", '
            '"perspective_angle": "angle description", '
            '"product_type": "table_storage_bench"}\n\n'
            "product_type must be either \"table_storage_bench\" or \"upholstered_seating\""
        )

        image_part = {"mime_type": "image/jpeg", "data": image_bytes}

        return self._call_with_retry(
            prompt=prompt,
            image_part=image_part,
            parse_fn=self._parse_depth_response,
        )

    def _parse_depth_response(self, response) -> DepthResult:
        """Parse Gemini's JSON response into a DepthResult.

        Handles common malformations:
        - Strips markdown code fences (```json ... ```)
        - Removes trailing commas before closing braces
        - Clamps coordinates to [0.0, 1.0]

        Args:
            response: The Gemini API response object.

        Returns:
            A validated DepthResult with clamped coordinates.

        Raises:
            GeminiAPIError: If response is empty or JSON is unparseable.
        """
        if not response or not response.text:
            raise GeminiAPIError(
                "Gemini returned an empty response for depth analysis.",
                error_type="malformed",
            )

        text = response.text.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            # Remove first line (```json or ```) and last line (```)
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines).strip()

        # Fix trailing commas before closing braces/brackets
        text = re.sub(r",\s*([}\]])", r"\1", text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise GeminiAPIError(
                f"Failed to parse depth agent JSON response: {e}",
                error_type="malformed",
                original_error=e,
            ) from e

        # Extract fields with defaults for optional ones
        try:
            result = DepthResult(
                x1=float(data.get("x1", 0.0)),
                y1=float(data.get("y1", 0.0)),
                x2=float(data.get("x2", 0.0)),
                y2=float(data.get("y2", 0.0)),
                reasoning=str(data.get("reasoning", "")),
                perspective_angle=str(data.get("perspective_angle", "")),
                product_type=str(data.get("product_type", "upholstered_seating")),
            )
        except (TypeError, ValueError) as e:
            raise GeminiAPIError(
                f"Invalid field values in depth agent response: {e}",
                error_type="malformed",
                original_error=e,
            ) from e

        # Validate product_type is one of the allowed values
        valid_types = ("table_storage_bench", "upholstered_seating")
        if result.product_type not in valid_types:
            # Default to upholstered_seating if unrecognized
            result.product_type = "upholstered_seating"

        # Clamp coordinates to [0.0, 1.0]
        result.clamp_coordinates()

        return result

    def plan_annotations(
        self,
        image_bytes: bytes,
        dimensions: dict[str, float],
        subcategory: str,
        depth_coords: DepthResult | None,
        revision_rules: list[str],
        few_shot_examples: list[bytes] | None = None,
    ) -> AnnotationPlan:
        """Plan annotations using bounding-box approach.

        Asks Gemini for the product's bounding box, then calculates
        annotation line positions programmatically.
        """
        # Get image dimensions using PIL
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img_width, img_height = img.size
        except Exception:
            img_width, img_height = 0, 0

        # Step 1: Ask Gemini for the product bounding box
        bbox = self._get_product_bounding_box(image_bytes)
        print(f"[DEBUG] Bounding box: {bbox}")

        # Step 2: Calculate annotation positions from bounding box
        annotations = self._calculate_annotations_from_bbox(
            bbox, dimensions, depth_coords
        )

        # Clamp all coordinates
        for annotation in annotations:
            annotation.clamp_coordinates()

        # Debug: print final annotations
        for ann in annotations:
            print(f"[DEBUG] {ann.dimension_key}: ({ann.x1:.3f},{ann.y1:.3f})->({ann.x2:.3f},{ann.y2:.3f}) label@({ann.label_x:.3f},{ann.label_y:.3f})")

        return AnnotationPlan(
            annotations=annotations,
            subcategory=subcategory,
            image_width=img_width,
            image_height=img_height,
        )

    def _get_product_bounding_box(self, image_bytes: bytes) -> dict[str, float]:
        """Ask Gemini for the product's bounding box in fractional coordinates.

        Returns dict with keys: top, bottom, left, right, depth_top, depth_bottom
        All values are fractional 0.0-1.0.
        """
        prompt = (
            "<task_objective>\n"
            "You are a precise furniture product image analyzer. Your task is to identify the complete "
            "bounding box and dimensional measurement line coordinates for a furniture product shown in "
            "an image. The output will be used to generate accurate dimension overlay lines for product "
            "visualization.\n"
            "</task_objective>\n\n"
            "<coordinate_system>\n"
            "All coordinates use a normalized fractional system where:\n"
            "- (0.0, 0.0) represents the top-left corner of the image\n"
            "- (1.0, 1.0) represents the bottom-right corner of the image\n"
            "- All values must be between 0.0 and 1.0\n"
            "</coordinate_system>\n\n"
            "<analysis_instructions>\n"
            "Analyze the furniture product image and determine the following measurements with maximum precision:\n\n"
            "1. **Complete Product Bounding Box**\n"
            "   Identify the extreme boundaries of the ENTIRE product including ALL visible components:\n"
            "   - Backrest, armrests, seat cushions\n"
            "   - Legs, base, feet\n"
            "   - Shelves, drawers, tabletops\n"
            "   - Any protruding elements or decorative features\n\n"
            "   Required coordinates:\n"
            "   - `top`: y-coordinate of the HIGHEST visible pixel of the product (e.g., top of backrest, top of shelf)\n"
            "   - `bottom`: y-coordinate of the LOWEST visible pixel (e.g., bottom of legs where they meet the floor/shadow)\n"
            "   - `left`: x-coordinate of the LEFTMOST visible pixel of the entire product\n"
            "   - `right`: x-coordinate of the RIGHTMOST visible pixel of the entire product\n\n"
            "2. **Width Line Anchor Points (Base Level)**\n"
            "   Identify where the width measurement line should span at the base/bottom level:\n"
            "   - `front_left_x`: x-coordinate of the LEFTMOST point at the product's base/bottom level\n"
            "   - `front_right_x`: x-coordinate of the RIGHTMOST point at the product's base/bottom level\n"
            "   Note: These coordinates define the horizontal span of the WIDTH dimension line and should "
            "capture the full visible width at the bottom/base of the product.\n\n"
            "3. **Depth Line Coordinates (3D Perspective)**\n"
            "   The depth line visualizes the front-to-back measurement and must follow these STRICT rules:\n\n"
            "   **Placement Rules:**\n"
            "   - Must reflect the actual 3D perspective angle visible in THIS specific product image\n"
            "   - Must NEVER intersect or cross through the product body, cushions, or pillows\n"
            "   - Must be positioned in the UPPER-RIGHT whitespace area of the image\n\n"
            "   **Product-Specific Guidelines:**\n"
            "   - **For tables/storage/benches**: Position along the right edge of the visible top surface, "
            "running from the back-right corner to the front-right corner of the tabletop/surface\n"
            "   - **For upholstered seating (sofas/chairs)**: Position diagonally in the upper-right whitespace, "
            "matching the perspective recession angle of the product\n\n"
            "   Required coordinates:\n"
            "   - `depth_start_x`: x-coordinate where the depth line BEGINS (typically at the back/upper position)\n"
            "   - `depth_start_y`: y-coordinate where the depth line BEGINS (typically at the back/upper position)\n"
            "   - `depth_end_x`: x-coordinate where the depth line ENDS (typically at the front/lower position)\n"
            "   - `depth_end_y`: y-coordinate where the depth line ENDS (typically at the front/lower position)\n"
            "</analysis_instructions>\n\n"
            "<critical_reminders>\n"
            "- Measure the COMPLETE product extent, not just individual sections\n"
            "- The `top` coordinate should capture the absolute highest visible point\n"
            "- The `bottom` coordinate should capture the absolute lowest visible point (including shadows if they represent the floor contact)\n"
            "- Examine pixel-level boundaries for maximum accuracy\n"
            "- Ensure depth line placement respects the 3D perspective and avoids product occlusion\n"
            "</critical_reminders>\n\n"
            "<fewshot_examples>\n"
            "<example>\n"
            '<input>{"top": 0.08, "bottom": 0.82, "left": 0.12, "right": 0.93, '
            '"front_left_x": 0.12, "front_right_x": 0.80, '
            '"depth_start_x": 0.65, "depth_start_y": 0.10, '
            '"depth_end_x": 0.93, "depth_end_y": 0.55}</input>\n'
            "</example>\n"
            "</fewshot_examples>\n\n"
            "<output_format>\n"
            "Return ONLY a valid JSON object with the following structure, without any preamble, explanations, or additional text:\n"
            '{"top": <float>, "bottom": <float>, "left": <float>, "right": <float>, '
            '"front_left_x": <float>, "front_right_x": <float>, '
            '"depth_start_x": <float>, "depth_start_y": <float>, '
            '"depth_end_x": <float>, "depth_end_y": <float>}\n'
            "</output_format>\n\n"
            "Provide your JSON response immediately without any preamble."
        )

        image_part = {"mime_type": "image/jpeg", "data": image_bytes}

        return self._call_with_retry(
            prompt=prompt,
            image_part=image_part,
            parse_fn=self._parse_bbox_response,
        )

    def _parse_bbox_response(self, response) -> dict[str, float]:
        """Parse bounding box JSON response from Gemini."""
        if not response or not response.text:
            raise GeminiAPIError(
                "Gemini returned an empty response for bounding box.",
                error_type="malformed",
            )

        text = response.text.strip()
        print(f"[DEBUG] Raw Gemini response: {text[:500]}")

        # Strip markdown code fences
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines).strip()

        # Fix trailing commas
        text = re.sub(r",\s*([}\]])", r"\1", text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise GeminiAPIError(
                f"Failed to parse bounding box JSON: {e}",
                error_type="malformed",
                original_error=e,
            ) from e

        # Extract with defaults
        bbox = {
            "top": float(data.get("top", 0.15)),
            "bottom": float(data.get("bottom", 0.85)),
            "left": float(data.get("left", 0.10)),
            "right": float(data.get("right", 0.90)),
            "front_left_x": float(data.get("front_left_x", data.get("left", 0.10))),
            "front_right_x": float(data.get("front_right_x", data.get("right", 0.90))),
        }

        # Depth edge (optional — AI determines direction)
        if "depth_start_x" in data:
            bbox["depth_start_x"] = float(data["depth_start_x"])
            bbox["depth_start_y"] = float(data.get("depth_start_y", 0.15))
            bbox["depth_end_x"] = float(data.get("depth_end_x", 0.90))
            bbox["depth_end_y"] = float(data.get("depth_end_y", 0.60))

        # Detect if Gemini returned pixel coordinates instead of fractional
        # If any value > 1.0, assume they're pixel coordinates and normalize
        if max(bbox.values()) > 1.0:
            norm_w = getattr(self, '_bbox_img_width', 0) or 1000
            norm_h = getattr(self, '_bbox_img_height', 0) or 1000
            for k in bbox:
                if k in ["top", "bottom", "depth_start_y", "depth_end_y"]:
                    bbox[k] = bbox[k] / norm_h
                else:
                    bbox[k] = bbox[k] / norm_w
            print(f"[DEBUG] Converted pixel coords to fractional using img size {norm_w}x{norm_h}")

        # Clamp all values
        for k in bbox:
            bbox[k] = max(0.0, min(1.0, bbox[k]))

        return bbox

    def _calculate_annotations_from_bbox(
        self,
        bbox: dict[str, float],
        dimensions: dict[str, float],
        depth_coords: DepthResult | None,
    ) -> list[Annotation]:
        """Calculate annotation positions programmatically from bounding box.

        Uses fixed offsets from the bounding box edges to place lines
        in whitespace with consistent gaps.
        """
        annotations = []
        gap = 0.04  # Gap between product edge and annotation line
        label_offset = 0.03  # Additional offset for label from line

        top = bbox["top"]
        bottom = bbox["bottom"]
        left = bbox["left"]
        right = bbox["right"]
        front_left_x = bbox["front_left_x"]
        front_right_x = bbox["front_right_x"]

        # W (Width) — horizontal line below the product
        if "W" in dimensions:
            w_y = min(bottom + gap, 0.96)
            # Use left/right for full width span (front_left/right can be unreliable)
            w_x1 = left
            w_x2 = right
            annotations.append(Annotation(
                dimension_key="W",
                x1=w_x1,
                y1=w_y,
                x2=w_x2,
                y2=w_y,
                label=f'{dimensions["W"]}"W',
                label_x=(w_x1 + w_x2) / 2,
                label_y=min(w_y + label_offset, 0.99),
                label_anchor="top",
            ))

        # H (Height) — vertical line to the left of the product
        if "H" in dimensions:
            h_x = max(left - gap, 0.03)
            annotations.append(Annotation(
                dimension_key="H",
                x1=h_x,
                y1=top,
                x2=h_x,
                y2=bottom,
                label=f'{dimensions["H"]}"H',
                label_x=max(h_x - label_offset, 0.01),
                label_y=(top + bottom) / 2,
                label_anchor="right",
            ))

        # D (Depth) — ask AI specifically for the depth line direction
        if "D" in dimensions:
            if depth_coords:
                annotations.append(Annotation(
                    dimension_key="D",
                    x1=depth_coords.x1,
                    y1=depth_coords.y1,
                    x2=depth_coords.x2,
                    y2=depth_coords.y2,
                    label=f'{dimensions["D"]}"D',
                    label_x=(depth_coords.x1 + depth_coords.x2) / 2 + label_offset,
                    label_y=(depth_coords.y1 + depth_coords.y2) / 2,
                    label_anchor="left",
                ))
            else:
                # Use depth edge from bounding box if available
                d_x1 = bbox.get("depth_start_x")
                d_y1 = bbox.get("depth_start_y")
                d_x2 = bbox.get("depth_end_x")
                d_y2 = bbox.get("depth_end_y")

                if d_x1 is not None and d_y1 is not None and d_x2 is not None and d_y2 is not None:
                    # Validate: depth line should NOT be nearly vertical through the center
                    # (that would mean it's crossing through the product)
                    dx = abs(d_x2 - d_x1)
                    dy = abs(d_y2 - d_y1)
                    center_x = (left + right) / 2
                    is_through_center = (
                        abs(d_x1 - center_x) < 0.1 and abs(d_x2 - center_x) < 0.1 and dy > dx
                    )

                    if not is_through_center:
                        annotations.append(Annotation(
                            dimension_key="D",
                            x1=d_x1,
                            y1=d_y1,
                            x2=d_x2,
                            y2=d_y2,
                            label=f'{dimensions["D"]}"D',
                            label_x=(d_x1 + d_x2) / 2 + label_offset,
                            label_y=(d_y1 + d_y2) / 2 - label_offset,
                            label_anchor="left",
                        ))
                    else:
                        # AI returned a bad vertical line through center — use fallback
                        # Place D as horizontal line across top portion of product
                        d_y = top + (bottom - top) * 0.25
                        d_x1_fb = left + (right - left) * 0.35
                        d_x2_fb = right - (right - left) * 0.35
                        annotations.append(Annotation(
                            dimension_key="D",
                            x1=d_x1_fb,
                            y1=d_y,
                            x2=d_x2_fb,
                            y2=d_y,
                            label=f'{dimensions["D"]}"D',
                            label_x=(d_x1_fb + d_x2_fb) / 2,
                            label_y=d_y - label_offset,
                            label_anchor="bottom",
                        ))
                else:
                    # No depth edge data — place D as horizontal across upper portion
                    d_y = top + (bottom - top) * 0.25
                    d_x1_fb = left + (right - left) * 0.35
                    d_x2_fb = right - (right - left) * 0.35
                    annotations.append(Annotation(
                        dimension_key="D",
                        x1=d_x1_fb,
                        y1=d_y,
                        x2=d_x2_fb,
                        y2=d_y,
                        label=f'{dimensions["D"]}"D',
                        label_x=(d_x1_fb + d_x2_fb) / 2,
                        label_y=d_y - label_offset,
                        label_anchor="bottom",
                    ))

        # SH (Seat Height) — vertical line to the right
        if "SH" in dimensions:
            sh_x = right + gap
            # Seat height is typically about 40-60% of total height from bottom
            seat_top = bottom - (bottom - top) * 0.45
            annotations.append(Annotation(
                dimension_key="SH",
                x1=sh_x,
                y1=seat_top,
                x2=sh_x,
                y2=bottom,
                label=f'{dimensions["SH"]}"SH',
                label_x=sh_x + label_offset,
                label_y=(seat_top + bottom) / 2,
                label_anchor="left",
            ))

        # DIA (Diameter) — horizontal line at widest point
        if "DIA" in dimensions:
            dia_y = (top + bottom) / 2
            annotations.append(Annotation(
                dimension_key="DIA",
                x1=left,
                y1=dia_y,
                x2=right,
                y2=dia_y,
                label=f'{dimensions["DIA"]}"DIA',
                label_x=(left + right) / 2,
                label_y=dia_y - label_offset,
                label_anchor="bottom",
            ))

        # ID (Inner Depth) — similar to D
        if "ID" in dimensions:
            id_x = right + gap
            annotations.append(Annotation(
                dimension_key="ID",
                x1=id_x,
                y1=top,
                x2=id_x,
                y2=bottom,
                label=f'{dimensions["ID"]}"ID',
                label_x=id_x + label_offset,
                label_y=(top + bottom) / 2,
                label_anchor="left",
            ))

        return annotations

        # Construct and return AnnotationPlan
        plan = AnnotationPlan(
            annotations=annotations,
            subcategory=subcategory,
            image_width=img_width,
            image_height=img_height,
        )

        return plan

    def _parse_annotations_response(self, response) -> list[Annotation]:
        """Parse Gemini's JSON array response into a list of Annotation objects.

        Handles common malformations:
        - Strips markdown code fences (```json ... ```)
        - Removes trailing commas before closing braces/brackets
        - Clamps coordinates to [0.0, 1.0]

        Args:
            response: The Gemini API response object.

        Returns:
            A list of Annotation objects.

        Raises:
            GeminiAPIError: If response is empty or JSON is unparseable.
        """
        if not response or not response.text:
            raise GeminiAPIError(
                "Gemini returned an empty response for annotation planning.",
                error_type="malformed",
            )

        text = response.text.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines).strip()

        # Fix trailing commas before closing braces/brackets
        text = re.sub(r",\s*([}\]])", r"\1", text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise GeminiAPIError(
                f"Failed to parse annotation planner JSON response: {e}",
                error_type="malformed",
                original_error=e,
            ) from e

        # Ensure response is a list
        if not isinstance(data, list):
            raise GeminiAPIError(
                "Annotation planner response is not a JSON array.",
                error_type="malformed",
            )

        annotations = []
        valid_anchors = {"top", "bottom", "left", "right", "center"}

        for item in data:
            if not isinstance(item, dict):
                continue

            # Extract fields with defaults
            dimension_key = str(item.get("dimension_key", ""))
            if not dimension_key:
                continue

            label_anchor = str(item.get("label_anchor", "center"))
            if label_anchor not in valid_anchors:
                label_anchor = "center"

            try:
                annotation = Annotation(
                    dimension_key=dimension_key,
                    x1=float(item.get("x1", 0.0)),
                    y1=float(item.get("y1", 0.0)),
                    x2=float(item.get("x2", 0.0)),
                    y2=float(item.get("y2", 0.0)),
                    label=str(item.get("label", f'{dimension_key}')),
                    label_x=float(item.get("label_x", 0.0)),
                    label_y=float(item.get("label_y", 0.0)),
                    label_anchor=label_anchor,
                )
                annotations.append(annotation)
            except (TypeError, ValueError):
                # Skip malformed annotation entries
                continue

        return annotations

    def _call_with_retry(self, prompt: str, image_part: dict, parse_fn, content_parts: list | None = None):
        """Execute a Gemini API call with retry logic for transient errors.

        Handles:
        - Timeout: retry once with exponential backoff
        - Rate limit (429): retry once with exponential backoff
        - Auth failure: raise immediately with clear message
        - Other errors: raise as GeminiAPIError

        Args:
            prompt: The text prompt to send.
            image_part: Dict with mime_type and data for the image.
            parse_fn: Callable to parse the successful response.
            content_parts: Optional full content list (overrides prompt+image_part if provided).

        Returns:
            The parsed response from parse_fn.

        Raises:
            GeminiAPIError: On non-retryable errors or after retries exhausted.
        """
        backoff = self._INITIAL_BACKOFF_SECONDS
        # Use content_parts if provided, otherwise default to [prompt, image_part]
        parts = content_parts if content_parts is not None else [prompt, image_part]

        for attempt in range(self._MAX_RETRIES + 1):
            try:
                response = self.model.generate_content(
                    parts,
                    generation_config={"temperature": 0.4},
                )
                return parse_fn(response)

            except google_exceptions.DeadlineExceeded as e:
                if attempt < self._MAX_RETRIES:
                    time.sleep(backoff)
                    backoff *= self._BACKOFF_MULTIPLIER
                    continue
                raise GeminiAPIError(
                    "API timeout — please retry.",
                    error_type="timeout",
                    original_error=e,
                ) from e

            except google_exceptions.Unauthenticated as e:
                raise GeminiAPIError(
                    "Invalid GOOGLE_API_KEY. Check .env configuration.",
                    error_type="auth",
                    original_error=e,
                ) from e

            except google_exceptions.PermissionDenied as e:
                raise GeminiAPIError(
                    "Invalid GOOGLE_API_KEY. Check .env configuration.",
                    error_type="auth",
                    original_error=e,
                ) from e

            except google_exceptions.ResourceExhausted as e:
                if attempt < self._MAX_RETRIES:
                    time.sleep(backoff)
                    backoff *= self._BACKOFF_MULTIPLIER
                    continue
                raise GeminiAPIError(
                    "Rate limited. Waiting... Please retry later.",
                    error_type="rate_limit",
                    original_error=e,
                ) from e

            except google_exceptions.InvalidArgument as e:
                raise GeminiAPIError(
                    f"Invalid request to Gemini API: {e}",
                    error_type="malformed",
                    original_error=e,
                ) from e

            except GeminiAPIError:
                # Re-raise our own errors (e.g. from parse_fn)
                raise

            except Exception as e:
                raise GeminiAPIError(
                    f"Unexpected Gemini API error: {e}",
                    error_type="unknown",
                    original_error=e,
                ) from e

        # Should not reach here, but just in case
        raise GeminiAPIError("Retries exhausted.", error_type="timeout")
