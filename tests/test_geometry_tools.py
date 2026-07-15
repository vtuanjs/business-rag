"""Tests for the geometry domain tools: polygon/solid area & volume,
right-triangle/angle solving, coordinate geometry, and vector/transformation
ops."""

from tools.geometry.tools import (
    angle_solve,
    distance_between_points,
    midpoint,
    polygon_area,
    pythagorean_missing_leg,
    regular_polygon_properties,
    slope_and_line_equation,
    solid_volume,
    surface_area,
    transform_point,
    trig_ratio,
    vector_cross_product,
    vector_dot_product,
    vector_magnitude,
)


class TestPolygonArea:
    def test_rectangle_via_shoelace(self):
        result = polygon_area.invoke({"vertices": [[0, 0], [4, 0], [4, 3], [0, 3]]})
        assert result == "12"

    def test_too_few_vertices_rejected(self):
        assert polygon_area.invoke({"vertices": [[0, 0], [1, 1]]}).startswith("Error:")

    def test_malformed_vertex_rejected(self):
        assert polygon_area.invoke({"vertices": [[0, 0], [1, 1, 2], [2, 0]]}).startswith("Error:")


class TestRegularPolygonProperties:
    def test_hexagon(self):
        result = regular_polygon_properties.invoke({"num_sides": 6, "side_length": 4})
        assert "perimeter = 24" in result
        assert "interior_angle = 120" in result

    def test_too_few_sides_rejected(self):
        assert regular_polygon_properties.invoke({"num_sides": 2, "side_length": 4}).startswith(
            "Error:"
        )

    def test_negative_side_rejected(self):
        assert regular_polygon_properties.invoke({"num_sides": 5, "side_length": -1}).startswith(
            "Error:"
        )


class TestSolidVolume:
    def test_cube(self):
        assert solid_volume.invoke({"shape": "cube", "dim1": 3}) == "27"

    def test_rectangular_prism(self):
        result = solid_volume.invoke(
            {"shape": "rectangular_prism", "dim1": 2, "dim2": 3, "dim3": 4}
        )
        assert result == "24"

    def test_missing_dim_rejected(self):
        assert solid_volume.invoke({"shape": "cone", "dim1": 3}).startswith("Error:")

    def test_unknown_shape_rejected(self):
        assert solid_volume.invoke({"shape": "torus", "dim1": 3}).startswith("Error:")


class TestSurfaceArea:
    def test_cube(self):
        assert surface_area.invoke({"shape": "cube", "dim1": 3}) == "54"

    def test_sphere(self):
        result = surface_area.invoke({"shape": "sphere", "dim1": 5})
        assert result.startswith("314.159")

    def test_negative_dim_rejected(self):
        assert surface_area.invoke({"shape": "cube", "dim1": -3}).startswith("Error:")


class TestPythagoreanMissingLeg:
    def test_triple(self):
        assert pythagorean_missing_leg.invoke({"hypotenuse": 5, "known_leg": 3}) == "4"

    def test_leg_not_shorter_than_hypotenuse_rejected(self):
        assert pythagorean_missing_leg.invoke({"hypotenuse": 5, "known_leg": 5}).startswith(
            "Error:"
        )


class TestTrigRatio:
    def test_sin_30(self):
        assert trig_ratio.invoke({"value": 30, "function": "sin"}) == "0.5"

    def test_asin_out_of_domain_rejected(self):
        assert trig_ratio.invoke({"value": 2, "function": "asin"}).startswith("Error:")

    def test_unknown_function_rejected(self):
        assert trig_ratio.invoke({"value": 30, "function": "sec"}).startswith("Error:")


class TestAngleSolve:
    def test_triangle_third(self):
        assert angle_solve.invoke({"kind": "triangle_third", "angle_a": 50, "angle_b": 60}) == "70"

    def test_complementary(self):
        assert angle_solve.invoke({"kind": "complementary", "angle_a": 40}) == "50"

    def test_supplementary(self):
        assert angle_solve.invoke({"kind": "supplementary", "angle_a": 110}) == "70"

    def test_invalid_triangle_rejected(self):
        assert angle_solve.invoke(
            {"kind": "triangle_third", "angle_a": 170, "angle_b": 170}
        ).startswith("Error:")


class TestDistanceBetweenPoints:
    def test_three_four_five(self):
        assert distance_between_points.invoke({"x1": 0, "y1": 0, "x2": 3, "y2": 4}) == "5"


class TestMidpoint:
    def test_computes_midpoint(self):
        assert midpoint.invoke({"x1": 0, "y1": 0, "x2": 4, "y2": 2}) == "(2, 1)"


class TestSlopeAndLineEquation:
    def test_computes_slope_and_equation(self):
        result = slope_and_line_equation.invoke({"x1": 0, "y1": 0, "x2": 2, "y2": 4})
        assert result == "slope = 2, y = 2x + 0"

    def test_vertical_line(self):
        result = slope_and_line_equation.invoke({"x1": 3, "y1": 0, "x2": 3, "y2": 5})
        assert result == "slope = undefined, x = 3"

    def test_identical_points_rejected(self):
        assert slope_and_line_equation.invoke({"x1": 1, "y1": 1, "x2": 1, "y2": 1}).startswith(
            "Error:"
        )


class TestVectorMagnitude:
    def test_three_four(self):
        assert vector_magnitude.invoke({"x": 3, "y": 4}) == "5"


class TestVectorDotProduct:
    def test_computes_dot_product(self):
        result = vector_dot_product.invoke({"x1": 1, "y1": 2, "z1": 0, "x2": 3, "y2": 4, "z2": 0})
        assert result == "11"


class TestVectorCrossProduct:
    def test_unit_vectors(self):
        result = vector_cross_product.invoke({"x1": 1, "y1": 0, "z1": 0, "x2": 0, "y2": 1, "z2": 0})
        assert result == "[0, 0, 1]"


class TestTransformPoint:
    def test_translate(self):
        result = transform_point.invoke(
            {"x": 1, "y": 2, "operation": "translate", "dx": 3, "dy": -1}
        )
        assert result == "[4, 1]"

    def test_rotate_90(self):
        result = transform_point.invoke(
            {"x": 1, "y": 0, "operation": "rotate", "angle_degrees": 90}
        )
        assert result == "[0, 1]"

    def test_reflect_x(self):
        assert transform_point.invoke({"x": 2, "y": 3, "operation": "reflect_x"}) == "[2, -3]"

    def test_unknown_operation_rejected(self):
        assert transform_point.invoke({"x": 1, "y": 1, "operation": "shear"}).startswith("Error:")
