"""Unit normalization for air-quality pollutant concentrations."""

from __future__ import annotations

import math

CANONICAL_UNITS = {
    "pm25": "µg/m³",
    "pm10": "µg/m³",
    "no2": "µg/m³",
    "so2": "µg/m³",
    "o3": "µg/m³",
    "co": "mg/m³",
}


PPB_TO_UG_M3 = {
    "o3": 1.96,
}


PPM_TO_MG_M3_CO = 1.145
PPB_TO_MG_M3_CO = PPM_TO_MG_M3_CO / 1000.0


class UnitConversionError(ValueError):
    """Raised when a pollutant/unit combination cannot be normalized."""


def _normalize_unit(unit: str) -> str:
    return (
        unit.strip()
        .lower()
        .replace("μ", "µ")
    )


# Known provider unit-label corrections.
#
# Until late 2026 OpenAQ labelled the CPCB NO2, SO2 and CO feeds "ppb". They
# were never ppb. CPCB reports NO2 and SO2 in ug/m3 and CO in mg/m3, and that
# is what the numbers were.
#
# In December 2026 OpenAQ relabelled the same sensors. On 11 stations in Delhi
# and Bengaluru, every stored NO2 and SO2 reading equals today's ug/m3 reading
# exactly, and every stored CO reading is exactly a thousandth of today's
# ug/m3 one. See results/experiments/openaq_unit_labels_2026-12-19.txt.
#
# The earlier entry here read CO as ppm and left NO2 and SO2 as ppb, because
# the magnitudes looked plausible that way. They did, and it was wrong: NO2
# came out 1.88 times too high, SO2 2.62 times and CO 1.145 times. A plausible
# magnitude cannot tell two units apart when the factor between them is small.
#
# Only the old labels are listed, so data fetched with the new ones passes
# through untouched and both give the same concentration.
PROVIDER_UNIT_CORRECTIONS: dict[tuple[str, str], str] = {
    ("no2", "ppb"): "µg/m³",
    ("so2", "ppb"): "µg/m³",
    ("co", "ppb"): "mg/m³",
}


def correct_reported_unit(pollutant: str, unit: str) -> str:
    """Correct a known provider unit-label error before conversion.

    Returns the unit that should be used for conversion, which is the reported
    unit unless the pollutant and unit pair is a documented provider error.
    """

    key = (pollutant.strip().lower(), _normalize_unit(unit))

    return PROVIDER_UNIT_CORRECTIONS.get(key, unit)


def normalize_concentration(
    pollutant: str,
    value: float,
    unit: str,
) -> tuple[float, str]:

    pollutant = pollutant.strip().lower()

    if pollutant not in CANONICAL_UNITS:
        raise UnitConversionError(
            f"Unsupported pollutant: {pollutant}"
        )

    if value is None:
        raise UnitConversionError(
            "Concentration cannot be None."
        )

    value = float(value)

    if not math.isfinite(value):
        raise UnitConversionError(
            "Concentration must be a finite number."
        )

    # Correct a known provider unit-label error before converting. Doing it
    # here rather than at the call sites is deliberate: the correction was
    # previously a separate function that nothing invoked, so every CO reading
    # in the pipeline stayed three orders of magnitude low despite the fix
    # existing. A conversion routine that cannot be called without the
    # correction cannot be bypassed by accident again.
    unit = correct_reported_unit(pollutant, unit)

    unit = _normalize_unit(unit)
    canonical_unit = CANONICAL_UNITS[pollutant]

    mass_units = {
        "µg/m³",
        "ug/m3",
        "µg/m3",
        "ug/m³",
    }

    milligram_units = {
        "mg/m³",
        "mg/m3",
    }

    # A value already in its canonical unit passes through unchanged, so
    # normalizing twice gives the same answer as normalizing once. Without
    # this branch CO in mg/m3 was rejected outright, which made the function
    # unsafe to apply to its own output.
    if unit in milligram_units:
        if pollutant == "co":
            return value, canonical_unit

        return value * 1000.0, canonical_unit

    if unit in mass_units:
        if pollutant == "co":
            return value / 1000.0, canonical_unit

        return value, canonical_unit

    if pollutant in PPB_TO_UG_M3 and unit == "ppb":
        return (
            value * PPB_TO_UG_M3[pollutant],
            canonical_unit,
        )

    if pollutant == "co" and unit == "ppm":
        return (
            value * PPM_TO_MG_M3_CO,
            canonical_unit,
        )

    if pollutant == "o3" and unit == "ppm":
        return (
            value * 1000.0 * PPB_TO_UG_M3["o3"],
            canonical_unit,
        )

    raise UnitConversionError(
        f"Unsupported unit '{unit}' "
        f"for pollutant '{pollutant}'."
    )
