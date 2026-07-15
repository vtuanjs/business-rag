"""Raw geometry domain tools: polygon/solid area & volume, right-triangle and
angle solving, coordinate geometry, and 2D vector/transformation ops.
Deliberately does not re-implement `tools.measurement`'s circle/rectangle/
triangle/sphere/cylinder formulas — this domain complements those with the
rest of a standard geometry curriculum instead of duplicating them (measurement
stays the one place a *simple* shape's area/volume lives, per its own
docstring). Wrapped as a single sub-agent for callers in `tools.geometry.agent`.
"""

import math

from langchain_core.tools import tool

from tools.common import reject_out_of_range

from pkg.utils import format_number

_MAX_VERTICES = 200


@tool
def polygon_area(vertices: list[list[float]]) -> str:
    """Compute the area of a simple (non-self-intersecting) polygon from its
    vertices, in order, via the shoelace formula. `vertices` is a list of
    [x, y] pairs. Use this instead of doing the arithmetic yourself. Example:
    polygon_area([[0,0],[4,0],[4,3],[0,3]]) -> "12".
    """
    if len(vertices) < 3:
        return "Error: a polygon needs at least 3 vertices."
    if len(vertices) > _MAX_VERTICES:
        return f"Error: at most {_MAX_VERTICES} vertices supported."
    for point in vertices:
        if len(point) != 2:
            return "Error: each vertex must be an [x, y] pair."
    if err := reject_out_of_range(*(c for point in vertices for c in point)):
        return err
    total = 0.0
    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return format_number(abs(total) / 2)


@tool
def regular_polygon_properties(num_sides: int, side_length: float) -> str:
    """Compute a regular polygon's perimeter, area, and interior angle
    (degrees) from its number of sides and side length. Use this instead of
    doing the arithmetic yourself. Example: regular_polygon_properties(6, 4)
    -> "perimeter = 24, area = 41.5692194, interior_angle = 120".
    """
    if num_sides < 3:
        return "Error: a polygon needs at least 3 sides."
    if side_length <= 0:
        return "Error: side_length must be positive."
    if err := reject_out_of_range(num_sides, side_length):
        return err
    perimeter = num_sides * side_length
    area = (num_sides * side_length**2) / (4 * math.tan(math.pi / num_sides))
    interior_angle = (num_sides - 2) * 180 / num_sides
    return (
        f"perimeter = {format_number(perimeter)}, area = {format_number(area)}, "
        f"interior_angle = {format_number(interior_angle)}"
    )


_SOLID_VOLUME_SHAPES = {"cube", "rectangular_prism", "cone", "square_pyramid"}


@tool
def solid_volume(
    shape: str, dim1: float, dim2: float | None = None, dim3: float | None = None
) -> str:
    """Compute the volume of a solid exactly. `shape` is one of "cube"
    (dim1=side), "rectangular_prism" (dim1=length, dim2=width, dim3=height),
    "cone" (dim1=radius, dim2=height), or "square_pyramid" (dim1=base side,
    dim2=height). For sphere/cylinder volume use `sphere_volume`/
    `cylinder_volume` in the measurement domain instead. Example:
    solid_volume("cube", 3) -> "27".
    """
    if shape not in _SOLID_VOLUME_SHAPES:
        return f"Error: shape must be one of {', '.join(sorted(_SOLID_VOLUME_SHAPES))}."
    dims = [d for d in (dim1, dim2, dim3) if d is not None]
    if any(d <= 0 for d in dims):
        return "Error: dimensions must be positive."
    if err := reject_out_of_range(*dims):
        return err
    if shape == "cube":
        return format_number(dim1**3)
    if shape == "rectangular_prism":
        if dim2 is None or dim3 is None:
            return "Error: rectangular_prism needs dim1, dim2, and dim3."
        return format_number(dim1 * dim2 * dim3)
    if shape == "cone":
        if dim2 is None:
            return "Error: cone needs dim1 (radius) and dim2 (height)."
        return format_number((1 / 3) * math.pi * dim1**2 * dim2)
    if dim2 is None:
        return "Error: square_pyramid needs dim1 (base side) and dim2 (height)."
    return format_number((1 / 3) * dim1**2 * dim2)


_SURFACE_AREA_SHAPES = {"cube", "sphere", "rectangular_prism", "cone", "square_pyramid"}


@tool
def surface_area(
    shape: str, dim1: float, dim2: float | None = None, dim3: float | None = None
) -> str:
    """Compute the total surface area of a solid exactly. `shape` is one of
    "cube" (dim1=side), "sphere" (dim1=radius), "rectangular_prism"
    (dim1=length, dim2=width, dim3=height), "cone" (dim1=radius,
    dim2=slant_height), or "square_pyramid" (dim1=base side, dim2=slant
    height). Example: surface_area("cube", 3) -> "54".
    """
    if shape not in _SURFACE_AREA_SHAPES:
        return f"Error: shape must be one of {', '.join(sorted(_SURFACE_AREA_SHAPES))}."
    dims = [d for d in (dim1, dim2, dim3) if d is not None]
    if any(d <= 0 for d in dims):
        return "Error: dimensions must be positive."
    if err := reject_out_of_range(*dims):
        return err
    if shape == "cube":
        return format_number(6 * dim1**2)
    if shape == "sphere":
        return format_number(4 * math.pi * dim1**2)
    if shape == "rectangular_prism":
        if dim2 is None or dim3 is None:
            return "Error: rectangular_prism needs dim1, dim2, and dim3."
        return format_number(2 * (dim1 * dim2 + dim1 * dim3 + dim2 * dim3))
    if shape == "cone":
        if dim2 is None:
            return "Error: cone needs dim1 (radius) and dim2 (slant_height)."
        return format_number(math.pi * dim1 * (dim1 + dim2))
    if dim2 is None:
        return "Error: square_pyramid needs dim1 (base side) and dim2 (slant height)."
    return format_number(dim1**2 + 2 * dim1 * dim2)


@tool
def pythagorean_missing_leg(hypotenuse: float, known_leg: float) -> str:
    """Compute the missing leg of a right triangle given the hypotenuse and
    the other leg: leg = sqrt(hypotenuse^2 - known_leg^2). For the
    hypotenuse given both legs, use `right_triangle_hypotenuse` in the
    measurement domain instead. Example: pythagorean_missing_leg(5, 3) ->
    "4".
    """
    if hypotenuse <= 0 or known_leg <= 0:
        return "Error: hypotenuse and known_leg must be positive."
    if known_leg >= hypotenuse:
        return "Error: known_leg must be shorter than the hypotenuse."
    if err := reject_out_of_range(hypotenuse, known_leg):
        return err
    return format_number(math.sqrt(hypotenuse**2 - known_leg**2))


_TRIG_FUNCTIONS = {"sin", "cos", "tan", "asin", "acos", "atan"}


@tool
def trig_ratio(value: float, function: str) -> str:
    """Evaluate a trig function exactly. For "sin"/"cos"/"tan", `value` is an
    angle in degrees and the result is the ratio. For "asin"/"acos"/"atan",
    `value` is a ratio and the result is an angle in degrees. Use this
    instead of recalling trig values from memory. Example: trig_ratio(30,
    "sin") -> "0.5".
    """
    if function not in _TRIG_FUNCTIONS:
        return f"Error: function must be one of {', '.join(sorted(_TRIG_FUNCTIONS))}."
    if err := reject_out_of_range(value):
        return err
    try:
        if function == "sin":
            return format_number(math.sin(math.radians(value)))
        if function == "cos":
            return format_number(math.cos(math.radians(value)))
        if function == "tan":
            return format_number(math.tan(math.radians(value)))
        if function == "asin":
            return format_number(math.degrees(math.asin(value)))
        if function == "acos":
            return format_number(math.degrees(math.acos(value)))
        return format_number(math.degrees(math.atan(value)))
    except ValueError:
        return "Error: value out of domain for the chosen function."


_ANGLE_KINDS = {"triangle_third", "complementary", "supplementary"}


@tool
def angle_solve(kind: str, angle_a: float, angle_b: float | None = None) -> str:
    """Solve for a missing angle (degrees). `kind="triangle_third"` returns
    180 - angle_a - angle_b (needs angle_b, a triangle's third angle).
    `kind="complementary"` returns 90 - angle_a. `kind="supplementary"`
    returns 180 - angle_a. Use this instead of doing the arithmetic
    yourself. Example: angle_solve("triangle_third", 50, 60) -> "70".
    """
    if kind not in _ANGLE_KINDS:
        return f"Error: kind must be one of {', '.join(sorted(_ANGLE_KINDS))}."
    if err := reject_out_of_range(angle_a, *(v for v in (angle_b,) if v is not None)):
        return err
    if kind == "triangle_third":
        if angle_b is None:
            return "Error: triangle_third needs angle_a and angle_b."
        result = 180 - angle_a - angle_b
        if result <= 0:
            return "Error: angle_a + angle_b must be less than 180."
        return format_number(result)
    if angle_a <= 0 or angle_a >= 180:
        return "Error: angle_a must be between 0 and 180."
    if kind == "complementary":
        if angle_a >= 90:
            return "Error: complementary angles must each be less than 90."
        return format_number(90 - angle_a)
    return format_number(180 - angle_a)


@tool
def distance_between_points(x1: float, y1: float, x2: float, y2: float) -> str:
    """Compute the Euclidean distance between two 2D points exactly. Use this
    instead of doing the arithmetic yourself. Example:
    distance_between_points(0, 0, 3, 4) -> "5".
    """
    if err := reject_out_of_range(x1, y1, x2, y2):
        return err
    return format_number(math.hypot(x2 - x1, y2 - y1))


@tool
def midpoint(x1: float, y1: float, x2: float, y2: float) -> str:
    """Compute the midpoint of the segment between two 2D points. Use this
    instead of doing the arithmetic yourself. Example: midpoint(0, 0, 4, 2)
    -> "(2, 1)".
    """
    if err := reject_out_of_range(x1, y1, x2, y2):
        return err
    return f"({format_number((x1 + x2) / 2)}, {format_number((y1 + y2) / 2)})"


@tool
def slope_and_line_equation(x1: float, y1: float, x2: float, y2: float) -> str:
    """Compute the slope between two 2D points and the line's equation. Use
    this instead of doing the arithmetic yourself. Example:
    slope_and_line_equation(0, 0, 2, 4) -> "slope = 2, y = 2x + 0".
    """
    if err := reject_out_of_range(x1, y1, x2, y2):
        return err
    if x1 == x2:
        if y1 == y2:
            return "Error: the two points must be distinct."
        return f"slope = undefined, x = {format_number(x1)}"
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return (
        f"slope = {format_number(slope)}, y = {format_number(slope)}x + {format_number(intercept)}"
    )


@tool
def vector_magnitude(x: float, y: float, z: float = 0) -> str:
    """Compute the magnitude (length) of a 2D or 3D vector. Use this instead
    of doing the arithmetic yourself. Example: vector_magnitude(3, 4) -> "5".
    """
    if err := reject_out_of_range(x, y, z):
        return err
    return format_number(math.sqrt(x**2 + y**2 + z**2))


@tool
def vector_dot_product(x1: float, y1: float, z1: float, x2: float, y2: float, z2: float) -> str:
    """Compute the dot product of two 3D vectors (use z=0 for 2D vectors).
    Use this instead of doing the arithmetic yourself. Example:
    vector_dot_product(1, 2, 0, 3, 4, 0) -> "11".
    """
    if err := reject_out_of_range(x1, y1, z1, x2, y2, z2):
        return err
    return format_number(x1 * x2 + y1 * y2 + z1 * z2)


@tool
def vector_cross_product(x1: float, y1: float, z1: float, x2: float, y2: float, z2: float) -> str:
    """Compute the cross product of two 3D vectors (use z=0 for 2D vectors),
    returned as [x, y, z]. Use this instead of doing the arithmetic
    yourself. Example: vector_cross_product(1, 0, 0, 0, 1, 0) -> "[0, 0, 1]".
    """
    if err := reject_out_of_range(x1, y1, z1, x2, y2, z2):
        return err
    cx = y1 * z2 - z1 * y2
    cy = z1 * x2 - x1 * z2
    cz = x1 * y2 - y1 * x2
    return f"[{format_number(cx)}, {format_number(cy)}, {format_number(cz)}]"


_TRANSFORM_OPS = {"translate", "rotate", "reflect_x", "reflect_y", "scale"}


@tool
def transform_point(
    x: float,
    y: float,
    operation: str,
    dx: float = 0,
    dy: float = 0,
    angle_degrees: float = 0,
    scale_factor: float = 1,
) -> str:
    """Apply a 2D geometric transformation to a point and return the result
    as [x, y]. `operation` is one of "translate" (uses dx, dy), "rotate"
    (about the origin, uses angle_degrees), "reflect_x" (across the x-axis),
    "reflect_y" (across the y-axis), or "scale" (about the origin, uses
    scale_factor). Use this instead of doing the arithmetic yourself.
    Example: transform_point(1, 2, "translate", dx=3, dy=-1) -> "[4, 1]".
    """
    if operation not in _TRANSFORM_OPS:
        return f"Error: operation must be one of {', '.join(sorted(_TRANSFORM_OPS))}."
    if err := reject_out_of_range(x, y, dx, dy, angle_degrees, scale_factor):
        return err
    if operation == "translate":
        return f"[{format_number(x + dx)}, {format_number(y + dy)}]"
    if operation == "rotate":
        theta = math.radians(angle_degrees)
        # Round away the float noise `cos`/`sin` leave at "clean" angles (e.g.
        # cos(90deg) landing on 6.1e-17 instead of 0) before formatting.
        nx = round(x * math.cos(theta) - y * math.sin(theta), 10)
        ny = round(x * math.sin(theta) + y * math.cos(theta), 10)
        return f"[{format_number(nx)}, {format_number(ny)}]"
    if operation == "reflect_x":
        return f"[{format_number(x)}, {format_number(-y)}]"
    if operation == "reflect_y":
        return f"[{format_number(-x)}, {format_number(y)}]"
    return f"[{format_number(x * scale_factor)}, {format_number(y * scale_factor)}]"


RAW_TOOLS = [
    polygon_area,
    regular_polygon_properties,
    solid_volume,
    surface_area,
    pythagorean_missing_leg,
    trig_ratio,
    angle_solve,
    distance_between_points,
    midpoint,
    slope_and_line_equation,
    vector_magnitude,
    vector_dot_product,
    vector_cross_product,
    transform_point,
]
