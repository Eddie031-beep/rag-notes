import pytest

import ingest


def test_path_option_removed():
    with pytest.raises(SystemExit):
        ingest.build_parser().parse_args(["--path", "x"])
    assert ingest.build_parser().parse_args(["--rebuild"]).rebuild is True
