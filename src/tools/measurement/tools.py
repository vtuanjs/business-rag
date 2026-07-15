"""Raw measurement domain tools: unit conversion and geometry formulas.
Wrapped as a single sub-agent for callers in
`tools.measurement.agent`.
"""

import math

from langchain_core.tools import tool

from pkg.utils import format_number

_LENGTH_TO_METERS: dict[str, float] = {
    "mm": 0.001,
    "cm": 0.01,
    "m": 1.0,
    "km": 1000.0,
    "in": 0.0254,
    "ft": 0.3048,
    "yd": 0.9144,
    "mi": 1609.344,
}

_WEIGHT_TO_GRAMS: dict[str, float] = {
    "mg": 0.001,
    "g": 1.0,
    "kg": 1000.0,
    "oz": 28.349523125,
    "lb": 453.59237,
}

_VOLUME_TO_LITERS: dict[str, float] = {
    "ml": 0.001,
    "l": 1.0,
    "tsp": 0.00492892,
    "tbsp": 0.0147868,
    "cup": 0.24,
    "gal": 3.78541,
}

_SPEED_TO_MPS: dict[str, float] = {
    "mps": 1.0,
    "kph": 1000.0 / 3600.0,
    "mph": 1609.344 / 3600.0,
    "knot": 1852.0 / 3600.0,
}

_MAX_DIMENSION = 1e12


@tool
def convert_length(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a length between units exactly. Supported units: mm, cm, m,
    km, in, ft, yd, mi. Use this instead of recalling conversion factors from
    memory. Example: convert_length(1, "mi", "km") -> "1.609344".
    """
    if from_unit not in _LENGTH_TO_METERS or to_unit not in _LENGTH_TO_METERS:
        return f"Error: units must be one of {', '.join(sorted(_LENGTH_TO_METERS))}."
    meters = value * _LENGTH_TO_METERS[from_unit]
    return format_number(meters / _LENGTH_TO_METERS[to_unit])


@tool
def convert_weight(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a weight/mass between units exactly. Supported units: mg, g,
    kg, oz, lb. Use this instead of recalling conversion factors from memory.
    Example: convert_weight(1, "kg", "lb") -> "2.204622622".
    """
    if from_unit not in _WEIGHT_TO_GRAMS or to_unit not in _WEIGHT_TO_GRAMS:
        return f"Error: units must be one of {', '.join(sorted(_WEIGHT_TO_GRAMS))}."
    grams = value * _WEIGHT_TO_GRAMS[from_unit]
    return format_number(grams / _WEIGHT_TO_GRAMS[to_unit])


@tool
def convert_temperature(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a temperature between units exactly. Supported units: c
    (Celsius), f (Fahrenheit), k (Kelvin). Use this instead of doing the
    conversion arithmetic yourself. Example:
    convert_temperature(100, "c", "f") -> "212".
    """
    units = {"c", "f", "k"}
    if from_unit not in units or to_unit not in units:
        return f"Error: units must be one of {', '.join(sorted(units))}."
    if from_unit == "c":
        celsius = value
    elif from_unit == "f":
        celsius = (value - 32) * 5 / 9
    else:
        celsius = value - 273.15
    if to_unit == "c":
        result = celsius
    elif to_unit == "f":
        result = celsius * 9 / 5 + 32
    else:
        result = celsius + 273.15
        if result < 0:
            return "Error: result below absolute zero."
    return format_number(result)


@tool
def convert_volume(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a volume between units exactly. Supported units: ml, l, tsp,
    tbsp, cup, gal. Use this instead of recalling conversion factors from
    memory. Example: convert_volume(1, "gal", "l") -> "3.78541".
    """
    if from_unit not in _VOLUME_TO_LITERS or to_unit not in _VOLUME_TO_LITERS:
        return f"Error: units must be one of {', '.join(sorted(_VOLUME_TO_LITERS))}."
    liters = value * _VOLUME_TO_LITERS[from_unit]
    return format_number(liters / _VOLUME_TO_LITERS[to_unit])


@tool
def convert_speed(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a speed between units exactly. Supported units: mps (meters
    per second), kph, mph, knot. Use this instead of recalling conversion
    factors from memory. Example: convert_speed(60, "mph", "kph") ->
    "96.56064".
    """
    if from_unit not in _SPEED_TO_MPS or to_unit not in _SPEED_TO_MPS:
        return f"Error: units must be one of {', '.join(sorted(_SPEED_TO_MPS))}."
    mps = value * _SPEED_TO_MPS[from_unit]
    return format_number(mps / _SPEED_TO_MPS[to_unit])


@tool
def circle_properties(radius: float) -> str:
    """Compute the area and circumference of a circle from its radius
    exactly. Use this instead of doing the pi arithmetic yourself. Example:
    circle_properties(2) -> "area = 12.56637061, circumference = 12.56637061".
    """
    if radius < 0:
        return "Error: radius must be non-negative."
    if radius > _MAX_DIMENSION:
        return f"Error: radius too large (max {_MAX_DIMENSION:g})."
    area = math.pi * radius**2
    circumference = 2 * math.pi * radius
    return f"area = {format_number(area)}, circumference = {format_number(circumference)}"


@tool
def rectangle_properties(width: float, height: float) -> str:
    """Compute the area and perimeter of a rectangle exactly. Use this
    instead of doing the arithmetic yourself. Example:
    rectangle_properties(3, 4) -> "area = 12, perimeter = 14".
    """
    if width < 0 or height < 0:
        return "Error: width and height must be non-negative."
    if width > _MAX_DIMENSION or height > _MAX_DIMENSION:
        return f"Error: dimensions too large (max {_MAX_DIMENSION:g})."
    return (
        f"area = {format_number(width * height)}, perimeter = {format_number(2 * (width + height))}"
    )


@tool
def triangle_area(base: float, height: float) -> str:
    """Compute the area of a triangle from its base and height exactly:
    area = 0.5 * base * height. Use this instead of doing the arithmetic
    yourself. Example: triangle_area(6, 4) -> "12".
    """
    if base < 0 or height < 0:
        return "Error: base and height must be non-negative."
    if base > _MAX_DIMENSION or height > _MAX_DIMENSION:
        return f"Error: dimensions too large (max {_MAX_DIMENSION:g})."
    return format_number(0.5 * base * height)


@tool
def right_triangle_hypotenuse(leg_a: float, leg_b: float) -> str:
    """Compute the hypotenuse of a right triangle from its two legs exactly,
    via the Pythagorean theorem. Use this instead of doing the sqrt
    arithmetic yourself. Example: right_triangle_hypotenuse(3, 4) -> "5".
    """
    if leg_a < 0 or leg_b < 0:
        return "Error: legs must be non-negative."
    if leg_a > _MAX_DIMENSION or leg_b > _MAX_DIMENSION:
        return f"Error: legs too large (max {_MAX_DIMENSION:g})."
    return format_number(math.hypot(leg_a, leg_b))


@tool
def trapezoid_area(base_a: float, base_b: float, height: float) -> str:
    """Compute the area of a trapezoid from its two parallel bases and
    height exactly: area = 0.5 * (a + b) * height. Use this instead of doing
    the arithmetic yourself. Example: trapezoid_area(3, 5, 4) -> "16".
    """
    if base_a < 0 or base_b < 0 or height < 0:
        return "Error: base_a, base_b, and height must be non-negative."
    if any(x > _MAX_DIMENSION for x in (base_a, base_b, height)):
        return f"Error: dimensions too large (max {_MAX_DIMENSION:g})."
    return format_number(0.5 * (base_a + base_b) * height)


@tool
def sphere_volume(radius: float) -> str:
    """Compute the volume of a sphere from its radius exactly:
    V = (4/3) * pi * r^3. Use this instead of doing the pi arithmetic
    yourself. Example: sphere_volume(3) -> "113.0973355".
    """
    if radius < 0:
        return "Error: radius must be non-negative."
    if radius > _MAX_DIMENSION:
        return f"Error: radius too large (max {_MAX_DIMENSION:g})."
    return format_number((4 / 3) * math.pi * radius**3)


@tool
def cylinder_volume(radius: float, height: float) -> str:
    """Compute the volume of a right circular cylinder exactly:
    V = pi * r^2 * h. Use this instead of doing the pi arithmetic yourself.
    Example: cylinder_volume(2, 5) -> "62.83185307".
    """
    if radius < 0 or height < 0:
        return "Error: radius and height must be non-negative."
    if radius > _MAX_DIMENSION or height > _MAX_DIMENSION:
        return f"Error: dimensions too large (max {_MAX_DIMENSION:g})."
    return format_number(math.pi * radius**2 * height)


RAW_TOOLS = [
    convert_length,
    convert_weight,
    convert_temperature,
    convert_volume,
    convert_speed,
    circle_properties,
    rectangle_properties,
    triangle_area,
    right_triangle_hypotenuse,
    trapezoid_area,
    sphere_volume,
    cylinder_volume,
]
