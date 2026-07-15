"""Raw physics domain tools: introductory mechanics and circuits formulas,
which are easy to misapply (wrong unit, transposed variable) without a
computation aid. Wrapped as a single sub-agent for callers in
`tools.physics.agent`.
"""

import math

from langchain_core.tools import tool

from tools.common import reject_out_of_range

from pkg.utils import format_number


@tool
def kinematics_final_velocity(initial_velocity: float, acceleration: float, time: float) -> str:
    """Compute final velocity under constant acceleration exactly: v = v0 +
    a*t. Use this instead of doing the arithmetic yourself. Example:
    kinematics_final_velocity(0, 9.8, 5) -> "49".
    """
    if time < 0:
        return "Error: time must be non-negative."
    if err := reject_out_of_range(initial_velocity, acceleration, time):
        return err
    return format_number(initial_velocity + acceleration * time)


@tool
def kinetic_energy(mass: float, velocity: float) -> str:
    """Compute kinetic energy exactly: KE = 0.5 * m * v^2 (mass in kg,
    velocity in m/s, result in joules). Use this instead of doing the
    arithmetic yourself. Example: kinetic_energy(2, 3) -> "9".
    """
    if mass < 0:
        return "Error: mass must be non-negative."
    if err := reject_out_of_range(mass, velocity):
        return err
    return format_number(0.5 * mass * velocity**2)


@tool
def ohms_law(
    voltage: float | None = None, current: float | None = None, resistance: float | None = None
) -> str:
    """Solve Ohm's law (V = I * R) for whichever one of voltage, current, or
    resistance is left as None, given the other two. Exactly one argument
    must be omitted. Use this instead of rearranging the formula yourself.
    Example: ohms_law(voltage=12, resistance=4) -> "current = 3".
    """
    provided = {"voltage": voltage, "current": current, "resistance": resistance}
    missing = [name for name, value in provided.items() if value is None]
    if len(missing) != 1:
        return "Error: provide exactly two of voltage, current, resistance and omit the third."
    if missing == ["voltage"]:
        return f"voltage = {format_number(current * resistance)}"
    if missing == ["current"]:
        if resistance == 0:
            return "Error: resistance must not be zero."
        return f"current = {format_number(voltage / resistance)}"
    if current == 0:
        return "Error: current must not be zero."
    return f"resistance = {format_number(voltage / current)}"


_STANDARD_GRAVITY = 9.80665


@tool
def potential_energy(mass: float, height: float, gravity: float = _STANDARD_GRAVITY) -> str:
    """Compute gravitational potential energy exactly: PE = m * g * h (mass
    in kg, height in m, gravity in m/s^2, defaulting to Earth's 9.80665).
    Use this instead of doing the arithmetic yourself. Example:
    potential_energy(2, 10) -> "196.133".
    """
    if mass < 0 or height < 0:
        return "Error: mass and height must be non-negative."
    if err := reject_out_of_range(mass, height, gravity):
        return err
    return format_number(mass * gravity * height)


@tool
def momentum(mass: float, velocity: float) -> str:
    """Compute linear momentum exactly: p = m * v (mass in kg, velocity in
    m/s, result in kg*m/s). Use this instead of doing the arithmetic
    yourself. Example: momentum(2, 3) -> "6".
    """
    if mass < 0:
        return "Error: mass must be non-negative."
    if err := reject_out_of_range(mass, velocity):
        return err
    return format_number(mass * velocity)


@tool
def work_done(force: float, distance: float, angle_degrees: float = 0) -> str:
    """Compute work done by a constant force exactly: W = F * d * cos(theta)
    (force in newtons, distance in m, angle between force and displacement
    in degrees, defaulting to 0 i.e. force along the displacement). Use this
    instead of doing the arithmetic yourself. Example: work_done(10, 5) ->
    "50".
    """
    if distance < 0:
        return "Error: distance must be non-negative."
    if err := reject_out_of_range(force, distance):
        return err
    return format_number(force * distance * math.cos(math.radians(angle_degrees)))


@tool
def power(work: float, time: float) -> str:
    """Compute power exactly: P = W / t (work in joules, time in seconds,
    result in watts). Use this instead of doing the arithmetic yourself.
    Example: power(100, 4) -> "25".
    """
    if time <= 0:
        return "Error: time must be positive."
    if err := reject_out_of_range(work, time):
        return err
    return format_number(work / time)


@tool
def wave_speed(frequency: float, wavelength: float) -> str:
    """Compute wave speed exactly: v = f * lambda (frequency in Hz,
    wavelength in m, result in m/s). Use this instead of doing the
    arithmetic yourself. Example: wave_speed(50, 2) -> "100".
    """
    if frequency < 0 or wavelength < 0:
        return "Error: frequency and wavelength must be non-negative."
    if err := reject_out_of_range(frequency, wavelength):
        return err
    return format_number(frequency * wavelength)


_COULOMB_CONSTANT = 8.9875517923e9


@tool
def coulombs_law(charge1: float, charge2: float, distance: float) -> str:
    """Compute the electrostatic force between two point charges exactly:
    F = k * q1 * q2 / d^2 (charges in coulombs, distance in m, k =
    8.9875517923e9 N*m^2/C^2, result in newtons — positive means repulsive,
    negative means attractive). Use this instead of doing the arithmetic
    yourself. Example: coulombs_law(1e-6, 1e-6, 0.1) -> "0.8987551792".
    """
    if distance <= 0:
        return "Error: distance must be positive."
    if err := reject_out_of_range(charge1, charge2, distance):
        return err
    return format_number(_COULOMB_CONSTANT * charge1 * charge2 / distance**2)


RAW_TOOLS = [
    kinematics_final_velocity,
    kinetic_energy,
    ohms_law,
    potential_energy,
    momentum,
    work_done,
    power,
    wave_speed,
    coulombs_law,
]
