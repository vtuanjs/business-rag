"""Tests for the basic chemistry formula tools."""

from tools.chemistry.tools import (
    dilution,
    ideal_gas_law,
    molarity,
    moles_from_mass,
    percent_yield,
    ph_from_concentration,
)


class TestMolarity:
    def test_basic_case(self):
        assert molarity.invoke({"moles": 2, "volume_liters": 4}) == "0.5"

    def test_zero_volume_rejected(self):
        assert molarity.invoke({"moles": 2, "volume_liters": 0}).startswith("Error:")

    def test_negative_moles_rejected(self):
        assert molarity.invoke({"moles": -1, "volume_liters": 4}).startswith("Error:")


class TestMolesFromMass:
    def test_basic_case(self):
        assert moles_from_mass.invoke({"mass_grams": 36, "molar_mass": 18}) == "2"

    def test_zero_molar_mass_rejected(self):
        assert moles_from_mass.invoke({"mass_grams": 36, "molar_mass": 0}).startswith("Error:")

    def test_negative_mass_rejected(self):
        assert moles_from_mass.invoke({"mass_grams": -1, "molar_mass": 18}).startswith("Error:")


class TestIdealGasLaw:
    def test_solves_for_pressure(self):
        result = ideal_gas_law.invoke(
            {"volume_liters": 1, "moles": 1, "temperature_kelvin": 273.15}
        )
        assert result.startswith("pressure_kpa = 2271.09")

    def test_solves_for_volume(self):
        result = ideal_gas_law.invoke(
            {"pressure_kpa": 2270.981, "moles": 1, "temperature_kelvin": 273.15}
        )
        assert result.startswith("volume_liters = 1")

    def test_solves_for_moles(self):
        result = ideal_gas_law.invoke(
            {"pressure_kpa": 2270.981, "volume_liters": 1, "temperature_kelvin": 273.15}
        )
        assert result.startswith("moles = 0.9999")

    def test_solves_for_temperature(self):
        result = ideal_gas_law.invoke({"pressure_kpa": 2270.981, "volume_liters": 1, "moles": 1})
        assert result.startswith("temperature_kelvin = 273.1")

    def test_wrong_number_of_missing_args_rejected(self):
        assert ideal_gas_law.invoke({"volume_liters": 1, "moles": 1}).startswith("Error:")

    def test_all_provided_rejected(self):
        assert ideal_gas_law.invoke(
            {
                "pressure_kpa": 1,
                "volume_liters": 1,
                "moles": 1,
                "temperature_kelvin": 1,
            }
        ).startswith("Error:")


class TestPhFromConcentration:
    def test_neutral_water(self):
        assert ph_from_concentration.invoke({"hydrogen_ion_concentration": 1e-7}) == "7"

    def test_zero_concentration_rejected(self):
        assert ph_from_concentration.invoke({"hydrogen_ion_concentration": 0}).startswith("Error:")

    def test_negative_concentration_rejected(self):
        assert ph_from_concentration.invoke({"hydrogen_ion_concentration": -1}).startswith("Error:")


class TestDilution:
    def test_solves_for_concentration2(self):
        assert dilution.invoke({"concentration1": 10, "volume1": 1, "volume2": 5}) == (
            "concentration2 = 2"
        )

    def test_solves_for_volume2(self):
        assert dilution.invoke({"concentration1": 10, "volume1": 1, "concentration2": 2}) == (
            "volume2 = 5"
        )

    def test_both_provided_rejected(self):
        assert dilution.invoke(
            {"concentration1": 10, "volume1": 1, "concentration2": 2, "volume2": 5}
        ).startswith("Error:")

    def test_neither_provided_rejected(self):
        assert dilution.invoke({"concentration1": 10, "volume1": 1}).startswith("Error:")


class TestPercentYield:
    def test_basic_case(self):
        assert percent_yield.invoke({"actual_yield": 18, "theoretical_yield": 20}) == "90%"

    def test_zero_theoretical_rejected(self):
        assert percent_yield.invoke({"actual_yield": 18, "theoretical_yield": 0}).startswith(
            "Error:"
        )

    def test_negative_actual_rejected(self):
        assert percent_yield.invoke({"actual_yield": -1, "theoretical_yield": 20}).startswith(
            "Error:"
        )
