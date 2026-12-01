from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.utils.simple_pdf import build_pdf  # noqa: E402

DATASET = ROOT / "eval" / "dataset"

MARKDOWN_DOC = b"""# Solar Panel Handbook

Solar panels convert sunlight into electricity using photovoltaic cells made of silicon.

## Efficiency

Modern monocrystalline panels reach an efficiency of about 22 percent under standard test conditions.
Panel output drops by roughly 0.4 percent for every degree Celsius above 25 degrees.

## Maintenance

Panels should be cleaned twice a year with soft water and a non-abrasive brush.
Inverters typically need replacement after 10 to 15 years of service.
"""

TEXT_DOC = b"""Bee Keeping Basics

Colony Structure

A honey bee colony contains a single queen, a few hundred drones and tens of thousands of worker bees.
The queen can lay up to 2,000 eggs per day during the spring build-up.

Harvesting Honey

Honey is harvested when at least 80 percent of the frame cells are capped with wax.
"""


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_path=tmp_path / "test.db",
        chunk_size=400,
        chunk_overlap=60,
        llm_mode="extractive",
        openai_api_key=None,
        benchmark_dir=DATASET,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings))


@pytest.fixture
def pdf_bytes() -> bytes:
    return build_pdf(
        [
            ["Volcano Field Guide", "", "1. Formation", "Volcanoes form where magma reaches the surface of the crust.",
             "Most volcanoes are found along tectonic plate boundaries."],
            ["2. Eruption Types", "Strombolian eruptions eject incandescent cinder and lava bombs in short bursts.",
             "Plinian eruptions produce towering columns of ash reaching the stratosphere."],
            ["3. Monitoring", "Seismometers detect the swarms of small earthquakes that often precede an eruption."],
        ]
    )


@pytest.fixture
def populated(client: TestClient, pdf_bytes: bytes) -> TestClient:
    for name, data in (("solar.md", MARKDOWN_DOC), ("bees.txt", TEXT_DOC), ("volcano.pdf", pdf_bytes)):
        r = client.post("/api/documents", files={"file": (name, data)})
        assert r.status_code == 201, r.text
    return client
