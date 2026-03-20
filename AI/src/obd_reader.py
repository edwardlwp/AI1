from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .config import PATHS
from .data_loader import load_json


_CODE_RE = re.compile(r"^P([0-3]\d{3})$", re.IGNORECASE)


@dataclass(frozen=True)
class ObdDtcInfo:
    code: str
    title: str
    problem_summary: str
    possible_causes: list[str]
    recommended_actions: list[str]
    estimated_cost_range: tuple[float, float]


class OBDReader:
    def __init__(self):
        self._code_map: dict[str, str] = {}

    def load_mapping(self) -> None:
        mapping = load_json(PATHS.obd_codes_json)
        # The source JSON is commonly { "P1532": "..." }.
        self._code_map = {str(k).upper(): str(v) for k, v in mapping.items()}

    @staticmethod
    def _category_from_title(title: str) -> str:
        t = title.lower()
        if "misfire" in t:
            return "misfire"
        if "catalyst" in t:
            return "catalyst"
        if "oxygen" in t or "o2 sensor" in t or "ho2s" in t:
            return "oxygen_sensor"
        if "fuel trim" in t or "fuel composition" in t or "fuel level" in t:
            return "fuel_trim"
        if "throttle" in t:
            return "throttle"
        if "maf" in t or "air flow" in t:
            return "air_intake"
        if "evaporative" in t or "evap" in t or "purge" in t:
            return "evap"
        if "coolant" in t or "temperature" in t or "ect" in t:
            return "cooling"
        if "speed sensor" in t or "vehicle speed" in t:
            return "speed_sensor"
        if "pressure" in t or "boost" in t:
            return "pressure_boost"
        return "generic"

    def interpret(self, code: str) -> Optional[ObdDtcInfo]:
        if not code:
            return None
        code_norm = code.strip().upper()
        if not code_norm.startswith("P"):
            return None
        if code_norm not in self._code_map:
            return None

        title = self._code_map[code_norm]
        cat = self._category_from_title(title)

        if cat == "misfire":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Engine misfire detected. Misfires can damage the catalytic converter and reduce fuel efficiency.",
                possible_causes=["Spark plugs/coil issues", "Fuel injector problems", "Vacuum/air leaks", "Worn ignition wires"],
                recommended_actions=["Check spark plugs and ignition coils", "Inspect ignition timing and vacuum leaks", "Run freeze-frame data (if available)", "Perform compression/leak test if needed"],
                estimated_cost_range=(500, 2500),
            )
        if cat == "catalyst":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Catalyst efficiency below threshold. The catalytic converter may not be converting emissions effectively.",
                possible_causes=["Aging/failed catalytic converter", "Exhaust leak upstream", "O2 sensor issues", "Engine running rich/lean"],
                recommended_actions=["Inspect exhaust system for leaks", "Test O2 sensors", "Verify engine fuel trims", "Replace catalytic converter if confirmed faulty"],
                estimated_cost_range=(1500, 6500),
            )
        if cat == "oxygen_sensor":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="O2 (oxygen) sensor performance issue. Incorrect oxygen readings can cause poor fuel-air mixture control.",
                possible_causes=["Faulty O2 sensor", "Exhaust leak near sensor", "Contaminated sensor", "Wiring/connectors issue"],
                recommended_actions=["Inspect wiring and connectors", "Check for exhaust leaks", "Replace the O2 sensor (pre/post as specified)"],
                estimated_cost_range=(300, 1800),
            )
        if cat == "fuel_trim":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Fuel trim indicates engine is running too rich or too lean. This affects drivability and emissions.",
                possible_causes=["Air intake leaks", "Fuel delivery issues", "MAF sensor/air flow issues", "Fuel injector problems"],
                recommended_actions=["Check for vacuum/air leaks", "Inspect fuel pressure and filters", "Scan live data (MAF, O2, fuel trims)", "Address the root cause before replacing parts"],
                estimated_cost_range=(400, 2200),
            )
        if cat == "throttle":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Throttle control issue. The throttle body may be sticking or the sensor signal may be out of range.",
                possible_causes=["Throttle body buildup", "Faulty throttle position sensor", "Pedal sensor issues", "Wiring/connector issues"],
                recommended_actions=["Inspect throttle body for carbon buildup", "Clean or service throttle body", "Check sensors and wiring", "Perform throttle relearn/idle reset"],
                estimated_cost_range=(250, 1500),
            )
        if cat == "air_intake":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Air intake/MAF or airflow sensor problem. Incorrect airflow readings affect fuel metering.",
                possible_causes=["Dirty MAF sensor", "Intake leak", "Faulty sensor", "Wiring issue"],
                recommended_actions=["Inspect intake hoses and clamps", "Clean or replace MAF sensor as appropriate", "Check for intake leaks", "Reset adaptations after repair"],
                estimated_cost_range=(200, 1600),
            )
        if cat == "evap":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="EVAP system fault. A leak or control valve issue can trigger emissions-related DTCs.",
                possible_causes=["EVAP leak", "Faulty purge/vent valve", "Loose fuel cap", "Charcoal canister issues"],
                recommended_actions=["Check and reseat/replace fuel cap", "Smoke-test EVAP system", "Test purge/vent valves", "Replace failed EVAP components"],
                estimated_cost_range=(150, 1200),
            )
        if cat == "cooling":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Cooling/temperature system fault. Overheating can cause serious engine damage.",
                possible_causes=["Thermostat/coolant sensor failure", "Low coolant level", "Radiator fan issues", "Wiring issues"],
                recommended_actions=["Check coolant level and leaks", "Test thermostat and temperature sensor", "Verify fan operation", "Inspect wiring and connectors"],
                estimated_cost_range=(250, 1600),
            )
        if cat == "speed_sensor":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Vehicle speed sensor / speed input fault. This can affect shift quality and traction control.",
                possible_causes=["Faulty speed sensor", "Damaged wiring", "Wheel sensor gap/contamination", "Transmission input issues"],
                recommended_actions=["Inspect sensor wiring and connector", "Check sensor gap and cleanliness", "Replace sensor if confirmed", "Clear codes and road-test"],
                estimated_cost_range=(200, 1400),
            )
        if cat == "pressure_boost":
            return ObdDtcInfo(
                code=code_norm,
                title=title,
                problem_summary="Boost/pressure control fault. Could indicate issues with turbo, wastegate, or pressure sensors.",
                possible_causes=["Vacuum/boost leak", "Faulty boost sensor", "Wastegate solenoid issues", "Turbo-related fault"],
                recommended_actions=["Inspect vacuum/hoses for leaks", "Check boost sensor readings", "Test wastegate/valves", "Service turbo system if required"],
                estimated_cost_range=(600, 5000),
            )

        # Generic fallback
        return ObdDtcInfo(
            code=code_norm,
            title=title,
            problem_summary="A diagnostic trouble code was detected. The engine/computer system indicates a fault condition. Further diagnostics are needed.",
            possible_causes=["Wiring/connectors issues", "Sensor failure", "Related component malfunction", "Intermittent fault"],
            recommended_actions=["Perform a full diagnostic scan", "Inspect wiring/connector condition", "Test sensors/components related to the DTC description", "Clear codes and verify with a road test"],
            estimated_cost_range=(250, 1800),
        )

