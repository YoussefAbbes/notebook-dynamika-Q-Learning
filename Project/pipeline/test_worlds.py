"""python -m pytest -q test_worlds.py   (a few seconds)"""
import base64
import gzip
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).parent


def test_page_shows_the_built_viewer():
    page = AppTest.from_file(str(HERE / "worlds.py"), default_timeout=30).run()
    assert not page.exception and "must swing back" in page.caption[0].value and "only the original hill was used for training" in page.caption[0].value
    packed = (HERE / "worlds_page/index.html").read_text(encoding="utf-8")
    viewer = gzip.decompress(base64.b64decode(re.search(r'type="application/gzip">([^<]+)<', packed)[1])).decode()
    for name in ("PPO", "PPO, varied tracks", "PPO with maps", "PPO without maps", "Planner (near-perfect)", "Simple rule"):
        assert f'"actor":"{name}"' in viewer, name
    assert not re.search(r'(?:src|href)="?https?://', packed + viewer), "works without internet"
