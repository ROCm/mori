# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[3]


def test_file_ssd_settings_reach_the_child():
    config = (ROOT / "src/umbp/include/umbp/common/config.h").read_text()
    exporter = (ROOT / "src/umbp/standalone/server_env.h").read_text()
    keys = r'"(UMBP_SSD_[A-Z0-9_]+)"'
    loaded = set(re.findall(r"(?:getenv_\w+|std::getenv)\(\s*" + keys, config))
    exported = set(re.findall(r"(?:setenv|SetEnv)\(\s*" + keys, exporter))
    assert loaded
    assert loaded == exported


def test_umbp_design_links():
    # The design notes are outside the rendered Sphinx site.
    for path in (ROOT / "src/umbp/doc").glob("design-*.md"):
        for href in re.findall(r"\]\(([^\s)]+)\)", path.read_text()):
            url = urlsplit(href)
            if not url.scheme and not url.netloc and url.path:
                target = (path.parent / unquote(url.path)).resolve()
                assert target.is_relative_to(ROOT) and target.exists(), (path, href)
