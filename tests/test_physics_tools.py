"""Tests for the basic physics formula tools."""

from tools.physics.tools import (
    coulombs_law,
    kinematics_final_velocity,
    kinetic_energy,
    momentum,
    ohms_law,
    potential_energy,
    power,
    wave_speed,
    work_done,
)


class TestKinematicsFinalVelocity:
    def test_basic_case(self):
        assert (
            kinematics_final_velocity.invoke(
                {"initial_velocity": 0, "acceleration": 9.8, "time": 5}
            )
            == "49"
        )

    def test_negative_time_rejected(self):
        assert kinematics_final_velocity.invoke(
            {"initial_velocity": 0, "acceleration": 1, "time": -1}
        ).startswith("Error:")


class TestKineticEnergy:
    def test_basic_case(self):
        assert kinetic_energy.invoke({"mass": 2, "velocity": 3}) == "9"

    def test_negative_mass_rejected(self):
        assert kinetic_energy.invoke({"mass": -1, "velocity": 3}).startswith("Error:")


class TestOhmsLaw:
    def test_solves_for_current(self):
        assert ohms_law.invoke({"voltage": 12, "resistance": 4}) == "current = 3"

    def test_solves_for_voltage(self):
        assert ohms_law.invoke({"current": 3, "resistance": 4}) == "voltage = 12"

    def test_solves_for_resistance(self):
        assert ohms_law.invoke({"voltage": 12, "current": 3}) == "resistance = 4"

    def test_all_three_provided_rejected(self):
        assert ohms_law.invoke({"voltage": 12, "current": 3, "resistance": 4}).startswith("Error:")

    def test_zero_resistance_for_current_rejected(self):
        assert ohms_law.invoke({"voltage": 12, "resistance": 0}).startswith("Error:")


class TestPotentialEnergy:
    def test_default_gravity(self):
        assert potential_energy.invoke({"mass": 2, "height": 10}) == "196.133"

    def test_custom_gravity(self):
        assert potential_energy.invoke({"mass": 2, "height": 10, "gravity": 10}) == "200"

    def test_negative_mass_rejected(self):
        assert potential_energy.invoke({"mass": -1, "height": 10}).startswith("Error:")


class TestMomentum:
    def test_basic_case(self):
        assert momentum.invoke({"mass": 2, "velocity": 3}) == "6"

    def test_negative_mass_rejected(self):
        assert momentum.invoke({"mass": -1, "velocity": 3}).startswith("Error:")


class TestWorkDone:
    def test_default_angle(self):
        assert work_done.invoke({"force": 10, "distance": 5}) == "50"

    def test_opposing_angle_is_negative_work(self):
        assert work_done.invoke({"force": 10, "distance": 5, "angle_degrees": 180}) == "-50"

    def test_negative_distance_rejected(self):
        assert work_done.invoke({"force": 10, "distance": -5}).startswith("Error:")


class TestPower:
    def test_basic_case(self):
        assert power.invoke({"work": 100, "time": 4}) == "25"

    def test_zero_time_rejected(self):
        assert power.invoke({"work": 100, "time": 0}).startswith("Error:")


class TestWaveSpeed:
    def test_basic_case(self):
        assert wave_speed.invoke({"frequency": 50, "wavelength": 2}) == "100"

    def test_negative_frequency_rejected(self):
        assert wave_speed.invoke({"frequency": -1, "wavelength": 2}).startswith("Error:")


class TestCoulombsLaw:
    def test_basic_case(self):
        assert coulombs_law.invoke({"charge1": 1e-6, "charge2": 1e-6, "distance": 0.1}) == (
            "0.8987551792"
        )

    def test_zero_distance_rejected(self):
        assert coulombs_law.invoke({"charge1": 1e-6, "charge2": 1e-6, "distance": 0}).startswith(
            "Error:"
        )
