"""pytest configuration.

    python -m pytest -q                       # Rust (all cores) + pure Python
    python -m pytest -q --threads 4           # Rust on 4 threads
    python -m pytest -q --backend rust        # only the Rust library
    CUBOID_SEG_THREADS=2 python -m pytest -q  # same as --threads 2

--threads sets cuboid_seg.set_num_threads() for the whole session, so every Rust
call in every test uses that many threads (0 = all cores).
"""

import os

import pytest

import cuboid_seg


def pytest_addoption(parser):
    parser.addoption(
        "--threads",
        type=int,
        default=None,
        help="Rust worker threads for the tests (default: $CUBOID_SEG_THREADS or all cores)",
    )
    parser.addoption(
        "--backend",
        choices=["both", "rust", "python"],
        default="both",
        help="which implementation(s) to test",
    )


def _threads(config) -> int:
    n = config.getoption("--threads")
    if n is None and os.environ.get("CUBOID_SEG_THREADS"):
        n = int(os.environ["CUBOID_SEG_THREADS"])
    return int(n or 0)


def pytest_configure(config):
    if cuboid_seg.RUST_AVAILABLE:
        cuboid_seg.set_num_threads(_threads(config))


def pytest_report_header(config):
    if not cuboid_seg.RUST_AVAILABLE:
        return "cuboid_seg: Rust extension NOT built (only pure-Python tests run)"
    return (
        f"cuboid_seg {cuboid_seg.__version__}: Rust threads = {cuboid_seg.get_num_threads()} "
        f"(of {cuboid_seg.max_threads()} cores), backend = {config.getoption('--backend')}"
    )


@pytest.fixture(scope="session")
def threads() -> int:
    """Number of Rust threads the session uses."""
    return cuboid_seg.get_num_threads()


def _backends(config):
    choice = config.getoption("--backend")
    return ["rust", "python"] if choice == "both" else [choice]


def pytest_generate_tests(metafunc):
    if "impl" in metafunc.fixturenames:
        metafunc.parametrize("impl", _backends(metafunc.config), indirect=True)


@pytest.fixture
def impl(request):
    """The implementation under test: the cuboid_seg package (Rust) or cuboid_seg.pure_python.
    Both expose Cuboid, assign_points, optimize_cuboid, segment_cuboids, ..."""
    if request.param == "rust":
        if not cuboid_seg.RUST_AVAILABLE:
            pytest.skip("Rust extension not built")
        return cuboid_seg
    return cuboid_seg.pure_python


def pytest_collection_modifyitems(config, items):
    """Tests marked `rust` need the extension; skip them if it is missing or not selected."""
    skip = None
    if not cuboid_seg.RUST_AVAILABLE:
        skip = pytest.mark.skip(reason="Rust extension not built")
    elif config.getoption("--backend") == "python":
        skip = pytest.mark.skip(reason="--backend python")
    for item in items:
        if skip is not None and "rust" in item.keywords:
            item.add_marker(skip)
