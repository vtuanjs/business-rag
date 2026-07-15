"""Tests for the measurement domain tools: unit conversion and geometry."""

from tools.measurement.tools import (
    circle_properties,
    convert_length,
    convert_speed,
    convert_temperature,
    convert_volume,
    convert_weight,
    cylinder_volume,
    rectangle_properties,
    right_triangle_hypotenuse,
    sphere_volume,
    trapezoid_area,
    triangle_area,
)


class TestConvertLength:
    def test_miles_to_km(self):
        assert convert_length.invoke({"value": 1, "from_unit": "mi", "to_unit": "km"}) == "1.609344"

    def test_same_unit(self):
        assert convert_length.invoke({"value": 5, "from_unit": "m", "to_unit": "m"}) == "5"

    def test_unknown_unit_rejected(self):
        assert convert_length.invoke(
            {"value": 1, "from_unit": "furlong", "to_unit": "m"}
        ).startswith("Error:")


class TestConvertWeight:
    def test_kg_to_lb(self):
        result = convert_weight.invoke({"value": 1, "from_unit": "kg", "to_unit": "lb"})
        assert result.startswith("2.2046")

    def test_unknown_unit_rejected(self):
        assert convert_weight.invoke(
            {"value": 1, "from_unit": "stone", "to_unit": "kg"}
        ).startswith("Error:")


class TestConvertTemperature:
    def test_celsius_to_fahrenheit(self):
        assert convert_temperature.invoke({"value": 100, "from_unit": "c", "to_unit": "f"}) == "212"

    def test_fahrenheit_to_kelvin(self):
        assert (
            convert_temperature.invoke({"value": 32, "from_unit": "f", "to_unit": "k"}) == "273.15"
        )

    def test_below_absolute_zero_rejected(self):
        assert convert_temperature.invoke(
            {"value": -500, "from_unit": "c", "to_unit": "k"}
        ).startswith("Error:")

    def test_unknown_unit_rejected(self):
        assert convert_temperature.invoke(
            {"value": 1, "from_unit": "r", "to_unit": "c"}
        ).startswith("Error:")


class TestConvertVolume:
    def test_gallons_to_liters(self):
        assert convert_volume.invoke({"value": 1, "from_unit": "gal", "to_unit": "l"}) == "3.78541"

    def test_unknown_unit_rejected(self):
        assert convert_volume.invoke(
            {"value": 1, "from_unit": "barrel", "to_unit": "l"}
        ).startswith("Error:")


class TestConvertSpeed:
    def test_mph_to_kph(self):
        result = convert_speed.invoke({"value": 60, "from_unit": "mph", "to_unit": "kph"})
        assert result.startswith("96.56")

    def test_unknown_unit_rejected(self):
        assert convert_speed.invoke({"value": 1, "from_unit": "warp", "to_unit": "mps"}).startswith(
            "Error:"
        )


class TestCircleProperties:
    def test_computes_area_and_circumference(self):
        result = circle_properties.invoke({"radius": 2})
        assert "area = 12.56637061" in result
        assert "circumference = 12.56637061" in result

    def test_negative_radius_rejected(self):
        assert circle_properties.invoke({"radius": -1}).startswith("Error:")


class TestRectangleProperties:
    def test_computes_area_and_perimeter(self):
        assert rectangle_properties.invoke({"width": 3, "height": 4}) == "area = 12, perimeter = 14"

    def test_negative_dimension_rejected(self):
        assert rectangle_properties.invoke({"width": -1, "height": 4}).startswith("Error:")


class TestTriangleArea:
    def test_computes_area(self):
        assert triangle_area.invoke({"base": 6, "height": 4}) == "12"

    def test_negative_dimension_rejected(self):
        assert triangle_area.invoke({"base": -6, "height": 4}).startswith("Error:")


class TestRightTriangleHypotenuse:
    def test_pythagorean_triple(self):
        assert right_triangle_hypotenuse.invoke({"leg_a": 3, "leg_b": 4}) == "5"

    def test_negative_leg_rejected(self):
        assert right_triangle_hypotenuse.invoke({"leg_a": -3, "leg_b": 4}).startswith("Error:")


class TestTrapezoidArea:
    def test_computes_area(self):
        assert trapezoid_area.invoke({"base_a": 3, "base_b": 5, "height": 4}) == "16"

    def test_negative_dimension_rejected(self):
        assert trapezoid_area.invoke({"base_a": -3, "base_b": 5, "height": 4}).startswith("Error:")


class TestSphereVolume:
    def test_computes_volume(self):
        result = sphere_volume.invoke({"radius": 3})
        assert result.startswith("113.097")

    def test_negative_radius_rejected(self):
        assert sphere_volume.invoke({"radius": -1}).startswith("Error:")


class TestCylinderVolume:
    def test_computes_volume(self):
        result = cylinder_volume.invoke({"radius": 2, "height": 5})
        assert result.startswith("62.8318")

    def test_negative_dimension_rejected(self):
        assert cylinder_volume.invoke({"radius": -2, "height": 5}).startswith("Error:")
