"""Regenerate the bundled multi-page sample PDF (dataset/docs/heliocell_h10_manual.pdf).

Usage:  python eval/make_sample_pdf.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.simple_pdf import build_pdf, paginate  # noqa: E402

PARAGRAPHS = [
    "HelioCell H10 Home Battery - Installation and Owner's Manual",
    "1. Product Overview",
    "The HelioCell H10 is a wall-mounted lithium iron phosphate (LFP) battery that stores surplus electricity "
    "from rooftop solar panels for use in the evening or during a grid outage. Each unit provides 10 kilowatt-hours "
    "of usable energy capacity and a continuous power output of 5 kilowatts, with a peak output of 7.5 kilowatts for "
    "up to ten seconds to start motors and compressors.",
    "Up to four H10 units can be connected in parallel, giving a maximum system capacity of 40 kilowatt-hours. The "
    "round-trip efficiency of the battery is 94 percent, meaning that 94 percent of the energy used to charge the "
    "battery can be recovered when it is discharged.",
    "\f2. Safety Instructions",
    "Installation must be carried out by a certified electrician. Do not install the battery in a location exposed "
    "to direct sunlight, rain or flooding. The unit must not be installed in a bedroom or in a habitable living "
    "space. Keep a clearance of at least 30 centimetres on each side of the unit and 50 centimetres above it to "
    "allow airflow.",
    "If the battery emits smoke or an unusual smell, switch off the isolator, leave the area and contact the "
    "emergency services. Do not attempt to open the battery enclosure, which contains no user-serviceable parts.",
    "3. Installation Requirements",
    "The mounting wall must be able to support the 115 kilogram weight of the unit. The ambient operating "
    "temperature range is minus 10 to plus 50 degrees Celsius; charging is automatically paused below 0 degrees "
    "Celsius to protect the cells. The battery is rated IP65, so it may be installed outdoors under a shelter.",
    "The H10 connects to the home through the HelioCell Gateway, which must be installed next to the main "
    "electricity meter. The Gateway communicates with the battery over a shielded CAT6 cable no longer than 50 "
    "metres.",
    "\f4. Operating Modes",
    "Self-Consumption mode stores excess solar energy during the day and discharges it in the evening, minimising "
    "the electricity imported from the grid. Time-of-Use mode charges the battery from the grid when tariffs are "
    "cheapest, typically overnight, and discharges during peak-price periods. Backup Reserve mode keeps a "
    "configurable percentage of capacity, by default 20 percent, available exclusively for power outages.",
    "During a grid outage the Gateway disconnects the home from the grid within 200 milliseconds and the battery "
    "continues to power backed-up circuits. Operating modes can be changed at any time in the HelioCell mobile app.",
    "5. Maintenance",
    "The H10 requires no routine maintenance. Wipe the enclosure with a dry cloth every six months and check that "
    "the ventilation clearances are free of leaves and debris. Firmware updates are installed automatically over "
    "the internet between 01:00 and 04:00 local time.",
    "\f6. Status Lights and Error Codes",
    "A solid green light indicates normal operation. A pulsing blue light indicates that the battery is charging. "
    "A solid amber light indicates that the battery is in standby because it is fully charged or the temperature "
    "is outside the charging range. A flashing red light indicates a fault.",
    "Error code E07 indicates a loss of communication with the Gateway; check the CAT6 cable connections. Error "
    "code E12 indicates that the internal cell temperature has exceeded 60 degrees Celsius and the battery has "
    "shut down to protect itself; improve ventilation and wait for the unit to cool. Error code E21 indicates an "
    "insulation fault and requires a visit from a certified installer.",
    "7. Warranty",
    "HelioCell warrants the H10 for 10 years from the date of installation or 6,000 full charge cycles, whichever "
    "comes first. At the end of the warranty period the battery is guaranteed to retain at least 70 percent of its "
    "original capacity. The warranty is void if the unit is installed by an uncertified person.",
]

if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "dataset" / "docs" / "heliocell_h10_manual.pdf"
    out.write_bytes(build_pdf(paginate(PARAGRAPHS)))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
