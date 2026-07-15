"""Raw chemistry domain tools: intro-level stoichiometry and solution
formulas, easy to misapply (wrong unit, transposed variable) without a
computation aid. Wrapped as a single sub-agent for callers in
`tools.chemistry.agent`.
"""

import math

from langchain_core.tools import tool

from tools.common import reject_out_of_range

from pkg.utils import format_number

_GAS_CONSTANT = 8.314462618  # J / (mol*K)


@tool
def molarity(moles: float, volume_liters: float) -> str:
    """Compute molar concentration exactly: M = mol / L (moles of solute,
    volume of solution in liters, result in mol/L). Use this instead of
    doing the arithmetic yourself. Example: molarity(2, 4) -> "0.5".
    """
    if moles < 0 or volume_liters <= 0:
        return "Error: moles must be non-negative and volume_liters must be positive."
    if err := reject_out_of_range(moles, volume_liters):
        return err
    return format_number(moles / volume_liters)


@tool
def moles_from_mass(mass_grams: float, molar_mass: float) -> str:
    """Compute the amount of substance exactly: n = mass / M (mass in
    grams, molar mass in g/mol, result in moles). Use this instead of doing
    the arithmetic yourself. Example: moles_from_mass(36, 18) -> "2".
    """
    if mass_grams < 0:
        return "Error: mass_grams must be non-negative."
    if molar_mass <= 0:
        return "Error: molar_mass must be positive."
    if err := reject_out_of_range(mass_grams, molar_mass):
        return err
    return format_number(mass_grams / molar_mass)


@tool
def ideal_gas_law(
    pressure_kpa: float | None = None,
    volume_liters: float | None = None,
    moles: float | None = None,
    temperature_kelvin: float | None = None,
) -> str:
    """Solve the ideal gas law (P*V = n*R*T, R = 8.314462618 J/(mol*K)) for
    whichever one of pressure (kPa), volume (L), moles, or temperature (K)
    is left as None, given the other three. Exactly one argument must be
    omitted. Use this instead of rearranging the formula yourself. Example:
    ideal_gas_law(volume_liters=1, moles=1, temperature_kelvin=273.15) ->
    "pressure_kpa = 2270.981...".
    """
    provided = {
        "pressure_kpa": pressure_kpa,
        "volume_liters": volume_liters,
        "moles": moles,
        "temperature_kelvin": temperature_kelvin,
    }
    missing = [name for name, value in provided.items() if value is None]
    if len(missing) != 1:
        return (
            "Error: provide exactly three of pressure_kpa, volume_liters, moles, "
            "temperature_kelvin and omit the fourth."
        )
    if any(value is not None and value < 0 for value in provided.values()):
        return "Error: provided values must be non-negative."
    # P (kPa) * V (L) = n * R (J/mol*K, i.e. kPa*L/mol*K) * T (K)
    if missing == ["pressure_kpa"]:
        if volume_liters == 0:
            return "Error: volume_liters must not be zero."
        return f"pressure_kpa = {format_number(moles * _GAS_CONSTANT * temperature_kelvin / volume_liters)}"
    if missing == ["volume_liters"]:
        if pressure_kpa == 0:
            return "Error: pressure_kpa must not be zero."
        return f"volume_liters = {format_number(moles * _GAS_CONSTANT * temperature_kelvin / pressure_kpa)}"
    if missing == ["moles"]:
        if temperature_kelvin == 0:
            return "Error: temperature_kelvin must not be zero."
        return f"moles = {format_number(pressure_kpa * volume_liters / (_GAS_CONSTANT * temperature_kelvin))}"
    if moles == 0:
        return "Error: moles must not be zero."
    return f"temperature_kelvin = {format_number(pressure_kpa * volume_liters / (_GAS_CONSTANT * moles))}"


@tool
def ph_from_concentration(hydrogen_ion_concentration: float) -> str:
    """Compute pH exactly from the hydrogen ion concentration: pH =
    -log10([H+]) (concentration in mol/L). Use this instead of doing the
    logarithm yourself. Example: ph_from_concentration(1e-7) -> "7".
    """
    if hydrogen_ion_concentration <= 0:
        return "Error: hydrogen_ion_concentration must be positive."
    return format_number(-math.log10(hydrogen_ion_concentration))


@tool
def dilution(
    concentration1: float,
    volume1: float,
    concentration2: float | None = None,
    volume2: float | None = None,
) -> str:
    """Solve the dilution equation (C1*V1 = C2*V2) for whichever one of
    concentration2 or volume2 is left as None, given concentration1,
    volume1, and the other one. Exactly one of concentration2/volume2 must
    be omitted. Use this instead of rearranging the formula yourself.
    Example: dilution(10, 1, volume2=5) -> "concentration2 = 2".
    """
    if concentration1 < 0 or volume1 < 0:
        return "Error: concentration1 and volume1 must be non-negative."
    missing = [
        name
        for name, value in (("concentration2", concentration2), ("volume2", volume2))
        if value is None
    ]
    if len(missing) != 1:
        return "Error: provide exactly one of concentration2, volume2 and omit the other."
    if missing == ["concentration2"]:
        if volume2 == 0:
            return "Error: volume2 must not be zero."
        return f"concentration2 = {format_number(concentration1 * volume1 / volume2)}"
    if concentration2 == 0:
        return "Error: concentration2 must not be zero."
    return f"volume2 = {format_number(concentration1 * volume1 / concentration2)}"


@tool
def percent_yield(actual_yield: float, theoretical_yield: float) -> str:
    """Compute percent yield exactly: %yield = actual / theoretical * 100
    (same units for both, e.g. grams or moles). Use this instead of doing
    the arithmetic yourself. Example: percent_yield(18, 20) -> "90%".
    """
    if actual_yield < 0 or theoretical_yield < 0:
        return "Error: actual_yield and theoretical_yield must be non-negative."
    if theoretical_yield == 0:
        return "Error: theoretical_yield must not be zero."
    return f"{format_number(actual_yield / theoretical_yield * 100)}%"


RAW_TOOLS = [
    molarity,
    moles_from_mass,
    ideal_gas_law,
    ph_from_concentration,
    dilution,
    percent_yield,
]
