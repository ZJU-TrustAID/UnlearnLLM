"""Translation coverage and distributable assets for the standalone toolkit."""
import ast
import json
from pathlib import Path
import re
import shutil
from string import Formatter
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'unlearning_toolkit'
STATIC = PACKAGE / 'online_static'
HAN = re.compile(r'[\u4e00-\u9fff]')


def dictionary(language):
    source = (STATIC / 'lang' / f'{language}.js').read_text()
    return json.loads(re.search(r'Object\.assign\([^\n]*, (\{.*\})\);', source, re.S)[1])


def test_ui_keys_and_english_text():
    zh, en = dictionary('zh'), dictionary('en')
    assert zh.keys() == en.keys()
    assert not any(HAN.search(text) for text in en.values())
    used = set()
    for path in [STATIC / 'app.js', STATIC / 'index.html', PACKAGE / 'docs_static/index.html']:
        source = path.read_text()
        used |= set(re.findall(r'\b(?:t|tf)\("([^"]+)"', source))
        used |= set(re.findall(r'data-text(?:-title|-placeholder|-aria-label)?="([^"]+)"', source))
        assert not HAN.search(source), path
    assert used <= zh.keys(), sorted(used - zh.keys())


def test_server_messages_match_and_cover_phase_names():
    messages = {language: json.loads((PACKAGE / 'messages' / f'{language}.json').read_text()) for language in ['zh', 'en']}
    assert messages['zh'].keys() == messages['en'].keys()
    fields = lambda text: {(field, spec, conversion) for _, field, spec, conversion in Formatter().parse(text) if field is not None}
    for key, english in messages['en'].items():
        assert not HAN.search(english), key
        assert fields(english) == fields(messages['zh'][key]), key
    used = set()
    for name in ['engine/huggingface.py', 'data_sources.py', 'experiment.py', 'cli.py', 'hub_adapter.py', 'training_config.py', 'progress.py', 'online_server.py', 'docs_server.py']:
        tree = ast.parse((PACKAGE / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {'tr', 'phase'} and node.args and isinstance(node.args[0], ast.Constant):
                used.add(node.args[0].value)
    assert used <= messages['zh'].keys(), used - messages['zh'].keys()


def test_shared_runtime_matches_reference():
    reference = ROOT.parent / 'hallucination/web_demo/static'
    if not reference.is_dir():
        pytest.skip('Reference checkout is not present in a standalone installation')
    for name in ['lang.js', 'lang/shared.js']:
        assert (STATIC / name).read_bytes() == (reference / name).read_bytes()


def test_frontend_scripts_parse():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for script syntax checks')
    for path in list(STATIC.glob('*.js')) + list((STATIC / 'lang').glob('*.js')):
        result = subprocess.run([node, '--check', str(path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
