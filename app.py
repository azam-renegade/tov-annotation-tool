# Dimension Annotation Tool - Streamlit UI

import re
import os
import json
import base64
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from models import Annotation, AnnotationPlan
from analyzer import AnnotationAnalyzer, GeminiAPIError
from renderer import AnnotationRenderer
from revision_memory import RevisionMemory


# Recognized dimension keys (order matters: multi-char keys first to avoid partial matches)
RECOGNIZED_KEYS = ["SH", "DIA", "ID", "W", "H", "D"]


def parse_dimension_string(raw: str) -> dict[str, float]:
    """Parses a dimension string into {key: value} pairs.
    Supports W, H, D, SH, DIA, ID keys.
    Handles separators: ×, x, X, commas, spaces.
    Handles decimal values like 47.2.
    Returns empty dict if unparseable."""
    if not raw or not raw.strip():
        return {}

    result: dict[str, float] = {}

    # Build a regex pattern that matches: number (with optional decimal) followed by
    # optional quote/inch mark, then a recognized key.
    # Pattern: captures (value)(key) pairs like 47.2"W, 24"D, 16.3"H, 30"SH, 24"DIA, 18"ID
    # Key alternatives ordered longest-first to prevent partial matches
    keys_pattern = "|".join(RECOGNIZED_KEYS)
    # Match: a number (int or float), optional whitespace, optional quote/inch marks,
    # optional whitespace, then a key.
    # Lookahead: key must be followed by a separator (x, ×, comma, space), digit, quote,
    # end of string, or any non-alpha-uppercase char that isn't part of a longer key.
    pattern = re.compile(
        r'(\d+(?:\.\d+)?)\s*["\u2033\u201d]?\s*(' + keys_pattern + r')(?=[^A-Za-z]|[xX×]|\Z)',
        re.IGNORECASE
    )

    for match in pattern.finditer(raw):
        value_str = match.group(1)
        key_str = match.group(2).upper()
        # Only accept recognized keys
        if key_str in RECOGNIZED_KEYS:
            result[key_str] = float(value_str)

    return result


# ---------------------------------------------------------------------------
# Helper: Load few-shot examples from Dims Automation/
# ---------------------------------------------------------------------------

DIMS_AUTOMATION_DIR = Path(__file__).parent / "Dims Automation"


def _load_few_shot_examples() -> list[bytes] | None:
    """Load annotated example images from Dims Automation/ directory.

    Returns a list of image bytes for few-shot prompting, or None if empty.
    """
    if not DIMS_AUTOMATION_DIR.exists():
        return None

    examples = []
    for f in sorted(DIMS_AUTOMATION_DIR.iterdir()):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            try:
                examples.append(f.read_bytes())
            except OSError:
                continue

    return examples if examples else None


# ---------------------------------------------------------------------------
# Helper: Check if auto-trigger should fire for a given slot
# ---------------------------------------------------------------------------

def should_auto_trigger(slot_id: int) -> bool:
    """Return True if both image and dimensions are present and slot not yet processed."""
    image = st.session_state.get(f"slot_{slot_id}_image")
    dims = st.session_state.get(f"slot_{slot_id}_dimensions")
    processed = st.session_state.get(f"slot_{slot_id}_processed", False)
    return image is not None and bool(dims) and not processed


# ---------------------------------------------------------------------------
# Editor component helpers (Task 10.2)
# ---------------------------------------------------------------------------

EDITOR_HTML_PATH = Path(__file__).parent / "editor_component" / "index.html"


def _load_editor_html() -> str:
    """Load the Konva.js editor HTML template from disk."""
    return EDITOR_HTML_PATH.read_text(encoding="utf-8")


def build_editor_html(annotation_plan: AnnotationPlan, image_bytes: bytes | None = None) -> str:
    """Build the full editor HTML with embedded annotation plan data.

    Embeds the annotation plan JSON as a global variable that the editor
    component reads on load. Optionally includes a base64-encoded image URL
    for rendering the product image as the canvas background.
    """
    # Serialize annotation plan to dict for JSON embedding
    plan_data = {
        "annotations": [
            {
                "dimension_key": ann.dimension_key,
                "x1": ann.x1,
                "y1": ann.y1,
                "x2": ann.x2,
                "y2": ann.y2,
                "label": ann.label,
                "label_x": ann.label_x,
                "label_y": ann.label_y,
                "label_anchor": ann.label_anchor,
            }
            for ann in annotation_plan.annotations
        ],
        "subcategory": annotation_plan.subcategory,
        "image_width": annotation_plan.image_width,
        "image_height": annotation_plan.image_height,
    }

    # Include base64 image URL if available
    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        plan_data["image_url"] = f"data:image/jpeg;base64,{b64}"

    plan_json = json.dumps(plan_data)

    # Load the editor HTML template and inject the data
    editor_html = _load_editor_html()

    # Inject the annotation plan data as a script before the closing </body>
    injection_script = (
        f'<script>window.__ANNOTATION_PLAN__ = {plan_json};</script>'
    )
    # Insert before </body>
    editor_html = editor_html.replace("</body>", f"{injection_script}\n</body>")

    return editor_html


def render_editor(slot_id: int) -> None:
    """Render the Konva.js interactive editor for a slot.

    Uses a hidden text field approach: the Konva.js editor writes updated
    coordinates into a text field via JavaScript, then the user clicks
    Apply in Streamlit to read and apply the changes.
    """
    prefix = f"slot_{slot_id}_"
    annotation_plan = st.session_state.get(f"{prefix}annotation_plan")
    image_bytes = st.session_state.get(f"{prefix}image")

    if annotation_plan is None:
        st.info("No annotation plan available. Process an image first.")
        return

    # Build editor HTML with embedded data
    editor_html = build_editor_html(annotation_plan, image_bytes)

    # Calculate appropriate height based on image dimensions
    height = min(900, annotation_plan.image_height + 80) if annotation_plan.image_height > 0 else 750

    # Render the editor component
    components.html(editor_html, height=height, scrolling=True)

    st.caption(
        "💡 Drag the circles to move line endpoints. Drag labels to reposition text. "
        "Click **Apply Changes** in the canvas, then click the button below to re-render."
    )
    st.caption("⚠️ After pasting, click outside the text area first, then click Apply Changes.")

    # Initialize the JSON text area with current coords if not already set
    editor_key = f"{prefix}editor_json"
    if editor_key not in st.session_state:
        st.session_state[editor_key] = json.dumps(
            [
                {
                    "dimension_key": ann.dimension_key,
                    "x1": round(ann.x1, 3),
                    "y1": round(ann.y1, 3),
                    "x2": round(ann.x2, 3),
                    "y2": round(ann.y2, 3),
                    "label": ann.label,
                    "label_x": round(ann.label_x, 3),
                    "label_y": round(ann.label_y, 3),
                    "label_anchor": ann.label_anchor,
                }
                for ann in annotation_plan.annotations
            ],
            indent=2,
        )

    updated_json = st.text_area(
        "Paste updated coordinates here (from Copy button above)",
        height=200,
        key=editor_key,
    )

    if st.button("Apply Changes", key=f"{prefix}apply_json"):
        # Read the current value directly from session state
        current_value = st.session_state.get(editor_key, "")
        try:
            updated_annotations = json.loads(current_value)
            _apply_updated_annotations(slot_id, updated_annotations)
            st.rerun()
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            st.error(f"Invalid JSON: {e}")


def _apply_updated_annotations(slot_id: int, updated_annotations: list[dict]) -> None:
    """Apply updated annotation coordinates and re-render the image.

    Takes the updated annotation list from the editor, rebuilds the
    AnnotationPlan, and re-renders the final image using the renderer.
    """
    prefix = f"slot_{slot_id}_"
    current_plan = st.session_state.get(f"{prefix}annotation_plan")
    image_bytes = st.session_state.get(f"{prefix}image")

    if current_plan is None or image_bytes is None:
        return

    # Build updated Annotation objects
    new_annotations = []
    for ann_data in updated_annotations:
        annotation = Annotation(
            dimension_key=ann_data["dimension_key"],
            x1=float(ann_data["x1"]),
            y1=float(ann_data["y1"]),
            x2=float(ann_data["x2"]),
            y2=float(ann_data["y2"]),
            label=ann_data["label"],
            label_x=float(ann_data["label_x"]),
            label_y=float(ann_data["label_y"]),
            label_anchor=ann_data.get("label_anchor", "center"),
        )
        annotation.clamp_coordinates()
        new_annotations.append(annotation)

    # Create updated plan
    updated_plan = AnnotationPlan(
        annotations=new_annotations,
        subcategory=current_plan.subcategory,
        image_width=current_plan.image_width,
        image_height=current_plan.image_height,
    )

    # Re-render the image with updated positions
    renderer = AnnotationRenderer()
    annotated_bytes = renderer.annotate_image(image_bytes, updated_plan)

    # Update session state
    st.session_state[f"{prefix}annotation_plan"] = updated_plan
    st.session_state[f"{prefix}annotated_image"] = annotated_bytes


# ---------------------------------------------------------------------------
# Pipeline orchestration (Task 9.3)
# ---------------------------------------------------------------------------

def run_pipeline(
    slot_id: int,
    image: bytes,
    dimension_string: str,
    revision_text: str | None = None,
) -> None:
    """Orchestrates the full annotation pipeline for a slot.

    Steps:
    1. Parse dimension string
    2. Identify subcategory via Gemini
    3. Load revision memory rules for the subcategory
    4. Conditionally invoke depth agent (if 'D' in parsed dims)
    5. Plan annotations
    6. Render annotated image
    7. Store results in session state

    Errors are stored per-slot and do not affect other slots.
    """
    prefix = f"slot_{slot_id}_"
    api_key = st.session_state.get("google_api_key", "")

    try:
        # Step 1: Parse dimension string
        parsed_dims = parse_dimension_string(dimension_string)
        if not parsed_dims:
            st.session_state[f"{prefix}error"] = (
                "Could not parse dimensions. Expected format: 47.2\"W × 24\"D × 16.3\"H"
            )
            st.session_state[f"{prefix}processed"] = True
            return

        st.session_state[f"{prefix}parsed_dims"] = parsed_dims

        # Step 2: Identify subcategory
        analyzer = AnnotationAnalyzer(api_key=api_key)
        subcategory = analyzer.identify_subcategory(image)
        st.session_state[f"{prefix}subcategory"] = subcategory

        # Step 3: Load revision memory rules
        memory = RevisionMemory()
        revision_rules = memory.get_rules(subcategory)

        # If revision text is provided, append it to rules
        if revision_text:
            revision_rules = revision_rules + [revision_text]

        # Step 4: Skip depth agent — bounding box approach handles D placement
        depth_coords = None

        # Step 5: Plan annotations
        annotation_plan = analyzer.plan_annotations(
            image_bytes=image,
            dimensions=parsed_dims,
            subcategory=subcategory,
            depth_coords=depth_coords,
            revision_rules=revision_rules,
            few_shot_examples=None,  # Disabled: sample images are already-annotated outputs
        )
        st.session_state[f"{prefix}annotation_plan"] = annotation_plan

        # Step 6: Render annotated image
        renderer = AnnotationRenderer()
        annotated_bytes = renderer.annotate_image(image, annotation_plan)
        st.session_state[f"{prefix}annotated_image"] = annotated_bytes

        # Mark as processed, clear any previous error
        st.session_state[f"{prefix}processed"] = True
        st.session_state[f"{prefix}error"] = None

    except GeminiAPIError as e:
        st.session_state[f"{prefix}error"] = f"AI Error: {e.message}"
        st.session_state[f"{prefix}processed"] = True
    except Exception as e:
        st.session_state[f"{prefix}error"] = f"Unexpected error: {str(e)}"
        st.session_state[f"{prefix}processed"] = True


# ---------------------------------------------------------------------------
# Slot UI rendering (Task 9.2)
# ---------------------------------------------------------------------------

def render_slot(slot_id: int) -> None:
    """Renders a single slot with upload, input, output, and revision controls."""
    prefix = f"slot_{slot_id}_"

    st.subheader(f"Slot {slot_id + 1}")

    # Image file uploader (JPG/PNG/WebP)
    uploaded_file = st.file_uploader(
        "Upload product image",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"{prefix}uploader",
        help="Supported formats: JPG, PNG",
    )

    # Handle uploaded image
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        # Validate format by checking extension (streamlit already filters by type)
        filename = uploaded_file.name.lower()
        if not filename.endswith((".jpg", ".jpeg", ".png", ".webp")):
            st.error("Please upload JPG, PNG, or WebP")
        else:
            # Only update if image changed
            if st.session_state.get(f"{prefix}image") != image_bytes:
                st.session_state[f"{prefix}image"] = image_bytes
                st.session_state[f"{prefix}filename"] = uploaded_file.name
                # Reset processed flag to allow re-trigger
                st.session_state[f"{prefix}processed"] = False
                st.session_state[f"{prefix}annotated_image"] = None
                st.session_state[f"{prefix}error"] = None
    else:
        st.session_state[f"{prefix}image"] = None

    # Dimension string text input
    dim_input = st.text_input(
        "Dimension string",
        value=st.session_state.get(f"{prefix}dimensions", "") or "",
        key=f"{prefix}dim_input",
        placeholder='e.g. 47.2"W × 24"D × 16.3"H',
    )

    # Update session state if dimension changed
    if dim_input != st.session_state.get(f"{prefix}dimensions"):
        st.session_state[f"{prefix}dimensions"] = dim_input
        # Reset processed flag to allow re-trigger
        st.session_state[f"{prefix}processed"] = False
        st.session_state[f"{prefix}annotated_image"] = None
        st.session_state[f"{prefix}error"] = None

    # Process button — allows user to fill all slots first, then process
    if st.session_state.get(f"{prefix}image") and st.session_state.get(f"{prefix}dimensions"):
        if not st.session_state.get(f"{prefix}processed"):
            if st.button("▶ Process", key=f"{prefix}process_btn"):
                with st.spinner("Processing annotations..."):
                    run_pipeline(
                        slot_id=slot_id,
                        image=st.session_state[f"{prefix}image"],
                        dimension_string=st.session_state[f"{prefix}dimensions"],
                    )

    # Display error if any
    error = st.session_state.get(f"{prefix}error")
    if error:
        st.error(error)

    # Display annotated output image
    annotated_image = st.session_state.get(f"{prefix}annotated_image")
    if annotated_image:
        st.image(annotated_image, caption="Annotated Image", use_container_width=True)

        # Download button and Regenerate button
        col_dl, col_regen = st.columns(2)
        with col_dl:
            # Use original filename with _tda suffix
            orig_name = st.session_state.get(f"{prefix}filename", "image.jpg")
            name_without_ext = orig_name.rsplit(".", 1)[0]
            download_name = f"{name_without_ext}_tda.jpg"
            st.download_button(
                label="Download Annotated JPEG",
                data=annotated_image,
                file_name=download_name,
                mime="image/jpeg",
                key=f"{prefix}download",
            )
        with col_regen:
            if st.button("🔄 Regenerate", key=f"{prefix}regenerate"):
                st.session_state[f"{prefix}processed"] = False
                st.session_state[f"{prefix}annotated_image"] = None
                st.session_state[f"{prefix}error"] = None
                st.session_state[f"{prefix}annotation_plan"] = None
                # Clear editor state too
                editor_key = f"{prefix}editor_json"
                if editor_key in st.session_state:
                    del st.session_state[editor_key]
                # Re-run pipeline immediately
                with st.spinner("Regenerating..."):
                    run_pipeline(
                        slot_id=slot_id,
                        image=st.session_state[f"{prefix}image"],
                        dimension_string=st.session_state[f"{prefix}dimensions"],
                    )
                st.rerun()

        # "Edit Annotations" expander with interactive Konva.js editor (Task 10.2)
        with st.expander("✏️ Edit Annotations"):
            render_editor(slot_id)

    # "Request Revision" expander with text input and submit (Task 9.4)
    with st.expander("Request Revision"):
        revision_text = st.text_input(
            "Describe what to change",
            key=f"{prefix}revision_input",
            placeholder="e.g. Move W line 10% lower to clear the product base",
        )
        if st.button("Submit Revision", key=f"{prefix}revision_submit"):
            if revision_text and st.session_state.get(f"{prefix}image"):
                # Save rule to revision memory
                subcategory = st.session_state.get(f"{prefix}subcategory", "Unknown")
                memory = RevisionMemory()
                memory.add_rule(subcategory, revision_text)

                # Re-run pipeline with revision context
                st.session_state[f"{prefix}processed"] = False
                st.session_state[f"{prefix}annotated_image"] = None
                st.session_state[f"{prefix}error"] = None

                with st.spinner("Re-processing with revision..."):
                    run_pipeline(
                        slot_id=slot_id,
                        image=st.session_state[f"{prefix}image"],
                        dimension_string=st.session_state.get(f"{prefix}dimensions", ""),
                        revision_text=revision_text,
                    )
                st.rerun()
            else:
                st.warning("Please provide revision text and ensure an image is uploaded.")


# ---------------------------------------------------------------------------
# Main entry point (Task 9.1)
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point. Sets up page config, sidebar, and 2×2 grid."""
    # Page configuration
    st.set_page_config(
        page_title="TOV Dimension Annotation Tool",
        layout="wide",
    )

    st.title("TOV Dimension Annotation Tool")

    # Load environment variables
    load_dotenv()
    # Try .env first, then Streamlit secrets (for cloud deployment)
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key or api_key == "your_key_here":
        try:
            api_key = st.secrets.get("GOOGLE_API_KEY", "")
        except (AttributeError, FileNotFoundError):
            api_key = ""

    # Display blocking error if API key is missing/invalid
    if not api_key or api_key.strip() == "" or api_key == "your_key_here":
        st.error(
            "**GOOGLE_API_KEY is missing or invalid.** "
            "Please configure your API key in the `.env` file. "
            "See `.env.example` for the expected format."
        )
        st.stop()

    # Store API key in session state for use by pipeline
    st.session_state["google_api_key"] = api_key

    # Initialize session state for all 4 slots
    for i in range(4):
        prefix = f"slot_{i}_"
        defaults = {
            f"{prefix}image": None,
            f"{prefix}dimensions": None,
            f"{prefix}parsed_dims": None,
            f"{prefix}subcategory": None,
            f"{prefix}annotation_plan": None,
            f"{prefix}annotated_image": None,
            f"{prefix}processed": False,
            f"{prefix}error": None,
        }
        for key, default_value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = default_value

    # Sidebar: Revision memory management
    with st.sidebar:
        st.header("Revision Memory")
        st.caption("Manage learned annotation rules per subcategory.")

        memory = RevisionMemory()

        # List categories with rules
        all_data = memory._data
        if all_data:
            st.subheader("Categories with rules")
            for category, rules in all_data.items():
                with st.expander(f"{category} ({len(rules)} rules)"):
                    for rule in rules:
                        st.write(f"• {rule}")
                    if st.button(f"Clear rules for {category}", key=f"clear_{category}"):
                        memory.clear_category(category)
                        st.rerun()
        else:
            st.info("No revision rules saved yet.")

        st.divider()
        if st.button("Clear All Revision Memory", type="secondary"):
            memory.clear_all()
            st.rerun()

    # Process All button
    if st.button("▶ Process All Slots", type="primary"):
        for i in range(4):
            if should_auto_trigger(i):
                run_pipeline(
                    slot_id=i,
                    image=st.session_state[f"slot_{i}_image"],
                    dimension_string=st.session_state[f"slot_{i}_dimensions"],
                )
        st.rerun()

    # 2×2 Grid layout
    row1_col1, row1_col2 = st.columns(2)
    row2_col1, row2_col2 = st.columns(2)

    with row1_col1:
        render_slot(0)

    with row1_col2:
        render_slot(1)

    with row2_col1:
        render_slot(2)

    with row2_col2:
        render_slot(3)


if __name__ == "__main__":
    main()
