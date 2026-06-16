"""Static subcategory rules for dimension annotation placement.

Each entry maps a product subcategory path to a dict of placement rules
describing where each dimension line should be positioned relative to the product.
"""

SUBCATEGORY_RULES: dict[str, dict] = {
    "Seating/Sofas/Sectional": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "upper_right_whitespace",
        "sh_position": "right_side_seat",
    },
    "Seating/Chairs/Accent Chair": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "upper_right_whitespace",
        "sh_position": "right_side_seat",
    },
    "Seating/Chairs/Dining Chair": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "upper_right_whitespace",
        "sh_position": "right_side_seat",
    },
    "Tables/Coffee Tables": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "top_surface_right_edge",
    },
    "Tables/Dining Tables": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "top_surface_right_edge",
    },
    "Tables/Side Tables": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "top_surface_right_edge",
    },
    "Tables/Console Tables": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "top_surface_right_edge",
    },
    "Storage/Bookcases": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "top_surface_right_edge",
    },
    "Storage/Cabinets": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "top_surface_right_edge",
    },
    "Bedroom/Beds": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "upper_right_whitespace",
    },
    "Bedroom/Nightstands": {
        "w_position": "bottom_front_edge",
        "h_position": "left_side",
        "d_position": "top_surface_right_edge",
    },
    "Lighting/Floor Lamps": {
        "w_position": "bottom_center",
        "h_position": "left_side",
    },
    "Lighting/Table Lamps": {
        "w_position": "bottom_center",
        "h_position": "left_side",
    },
}


def get_rules(subcategory_path: str) -> dict | None:
    """Look up static rules for a subcategory. Returns None if not found."""
    return SUBCATEGORY_RULES.get(subcategory_path)
