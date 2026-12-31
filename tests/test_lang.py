"""Bilingual HTTP contracts and task isolation; no model training is launched."""
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import yaml

from unlearnllm import docs_server, hub_adapter, lang, online_server, progress

HAN = re.compile(r"[\u4e00-\u9fff]")
PAYLOAD = {'model': 'org/model', 'model_source': 'huggingface', 'method': 'npo'}


@pytest.fixture
def http_service(monkeypatch, tmp_path):
    monkeypatch.setattr(online_server, 'ROOT', tmp_path)
    monkeypatch.setattr(online_server, 'MANAGER', online_server.TrainingManager())
    http = online_server.ThreadingHTTPServer(('127.0.0.1', 0), online_server.Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{http.server_port}'
    http.shutdown(); http.server_close(); thread.join(5)


def call(base, path, payload=None, headers=None):
    request = Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json', **(headers or {})})
    try:
        response = urlopen(request)
    except HTTPError as exc:
        response = exc
    with response:
        return response.status, json.load(response)


def test_language_precedence_and_context_reset(monkeypatch):
    monkeypatch.setenv('TRUSTLLM_LANG', 'en')
    headers = Message(); headers['X-TrustLLM-Lang'] = 'zh'
    assert lang.request_lang('lang=en', headers, {'lang': 'zh'}) == 'en'
    assert lang.request_lang('', headers, {'lang': 'en'}) == 'zh'
    assert lang.request_lang('', None, {'lang': 'zh'}) == 'zh'
    assert lang.request_lang() == 'en'
    assert lang.request_lang('lang=invalid') == 'zh'
    with lang.request_context('zh'):
        assert lang.current_lang() == 'zh'
    assert lang.current_lang() == 'en'


@pytest.mark.parametrize('benchmark', ['tofu', 'muse'])
def test_web_local_checks_and_start_use_same_requirements(http_service, tmp_path, monkeypatch, benchmark):
    from unlearnllm import training_config

    model = tmp_path / 'models' / 'local'
    payload = {**PAYLOAD, 'model_source': 'local', 'model': os.path.relpath(model, training_config.ROOT),
               'benchmark': benchmark}
    endpoint = '/api/train/validate?lang=zh'
    status, report = call(http_service, endpoint, payload)
    assert status == 200 and not report['valid'] and len(report['checks']) == 1
    assert str(model) in report['checks'][0]['name'] and not model.exists()
    model.mkdir(parents=True)
    (model / 'config.json').write_text('{}')
    report = call(http_service, endpoint, payload)[1]
    assert not report['valid'] and [item['ok'] for item in report['checks']] == [True, True, False]
    monkeypatch.setattr(online_server.subprocess, 'Popen', lambda *args, **kwargs: pytest.fail('unexpected worker'))
    status, error = call(http_service, '/api/train/start?lang=en', payload)
    assert status == 400 and 'Missing file: tokenizer_config.json' in error['error']
    (model / 'tokenizer_config.json').write_text('{}')
    assert call(http_service, endpoint, payload)[1]['valid']


def test_web_cannot_override_disabled_gpus(http_service, monkeypatch):
    monkeypatch.setattr('sys.platform', 'linux')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '-1')
    assert call(http_service, '/api/gpus') == (200, [])
    assert call(http_service, '/api/gpus?inventory=1')[1]['cuda_disabled']
    for action in ['validate', 'start']:
        status, body = call(http_service, f'/api/train/{action}?lang=en', {**PAYLOAD, 'gpus': [0]})
        assert status == 400 and 'not visible' in body['error']


def test_web_hf_snapshot_checks_do_not_download(http_service, tmp_path, monkeypatch):
    root = tmp_path / 'models'
    monkeypatch.setenv('TRUSTLLM_MODELS_ROOT', str(root))
    payload = {**PAYLOAD, 'benchmark': 'muse', 'model': 'muse-bench/MUSE-News_target'}
    endpoint = '/api/train/validate?lang=en'
    directory = root / payload['model']
    report = call(http_service, endpoint, payload)[1]
    assert report['valid'] and str(directory) in report['checks'][-1]['name'] and not root.exists()
    directory.mkdir(parents=True)
    (directory / 'config.json').write_text('{"model_type":"llama"}')
    (directory / 'model.safetensors').write_bytes(b'test')
    report = call(http_service, endpoint, payload)[1]
    assert report['valid'] and 'Incomplete local copy' in report['checks'][-1]['name']
    assert not (directory / 'tokenizer_config.json').exists()
    (directory / 'tokenizer_config.json').write_text('{}')
    (directory / 'tokenizer.model').write_bytes(b'test')
    assert 'Will use the local copy' in call(http_service, endpoint, payload)[1]['checks'][-1]['name']
    assert call(http_service, endpoint, {**payload, 'model':'invalid/id/format'})[0] == 400


def test_http_language_and_parallel_clients(http_service, monkeypatch):
    monkeypatch.delenv('TRUSTLLM_LANG', raising=False)
    health = call(http_service, '/api/health?lang=en')[1]
    assert health['languages'] == ['zh', 'en'] and health['default_lang'] == 'zh'
    monkeypatch.setenv('TRUSTLLM_LANG', 'en')
    assert call(http_service, '/api/health')[1]['default_lang'] == 'en'
    monkeypatch.delenv('TRUSTLLM_LANG')
    def validate(language):
        status, body = call(http_service, '/api/train/validate', {}, {'X-TrustLLM-Lang': language})
        assert status == 400
        assert bool(HAN.search(body['error'])) == (language == 'zh')
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(validate, ['zh', 'en'] * 8))
    assert HAN.search(call(http_service, '/api/train/paths', {})[1]['error'])
    assert not HAN.search(call(http_service, '/api/train/paths', {'lang': 'zh'}, {'X-TrustLLM-Lang': 'en'})[1]['error'])
    assert HAN.search(call(http_service, '/api/train/paths?lang=zh', {'lang': 'en'}, {'X-TrustLLM-Lang': 'en'})[1]['error'])
    assert not HAN.search(call(http_service, '/api/train/paths', {'lang': 'en'})[1]['error'])
    for benchmark in ['tofu', 'muse']:
        status, body = call(http_service, '/api/train/validate?lang=en', {**PAYLOAD, 'benchmark': benchmark})
        assert status == 200 and body['valid']
    status, body = call(http_service, '/api/train/start?lang=en', [])
    assert status == 400 and 'JSON object' in body['error']
    status, body = call(http_service, '/api/train/logs?offset=bad&lang=en')
    assert status == 400 and not HAN.search(body['error'])
    for prefix in ['', '/guide']:
        for asset in ['lang.js', 'lang/zh.js', 'lang/en.js', 'lang/shared.js', 'page-lang.js']:
            with urlopen(http_service + prefix + '/' + asset + '?lang=en') as response:
                assert response.status == 200


def test_training_job_retains_submission_language(http_service, monkeypatch):
    environments = []
    class Process:
        pid = 12345
        stdout = io.StringIO('English progress\n')
        def wait(self): return 0
        def poll(self): return 0
    def launch(*args, **kwargs):
        environments.append(kwargs['env'])
        return Process()
    monkeypatch.setattr(online_server.subprocess, 'Popen', launch)
    status, job = call(http_service, '/api/train/start', {**PAYLOAD, 'lang': 'zh'}, {'X-TrustLLM-Lang': 'en'})
    assert status == 200 and job['lang'] == 'en'
    assert environments[0]['TRUSTLLM_LANG'] == 'en'
    assert call(http_service, '/api/train/status?lang=zh')[1]['lang'] == 'en'
    assert call(http_service, '/api/train/logs?offset=0&lang=zh')[1]['lang'] == 'en'


def test_stale_tab_cannot_follow_or_stop_replacement_job(http_service):
    manager = online_server.MANAGER
    manager.job = {'id': 'new-job', 'status': 'running', 'output_dir': 'private-output'}
    manager.logs = ['new log']
    assert call(http_service, '/api/train/status?job_id=old-job') == (200, {'status': 'idle'})
    assert call(http_service, '/api/train/logs?job_id=old-job')[1]['lines'] == []
    assert call(http_service, '/api/train/logs?job_id=new-job')[1]['lines'] == ['new log']
    for payload in [{}, {'job_id': 'old-job'}]:
        assert call(http_service, '/api/train/stop', payload)[0] == 400
    assert call(http_service, '/api/train/start?lang=zh', PAYLOAD) == (400, {'error': '已有训练任务正在运行'})
    assert call(http_service, '/api/train/status?job_id=new-job')[1]['status'] == 'running'
    assert call(http_service, '/api/train/stop', {'job_id': 'new-job'})[0] == 200


def test_heartbeat_inherits_request_context(monkeypatch, capsys):
    monkeypatch.setenv('TRUSTLLM_LANG', 'zh')
    with lang.request_context('en'):
        with progress.phase('msg.loading.model', interval=0.01):
            time.sleep(0.04)
    output = capsys.readouterr().out
    assert '[progress/msg.loading.model]' in output
    assert 'Loading model complete' in output
    assert not HAN.search(output)
    assert lang.current_lang() == 'zh'


@pytest.mark.parametrize('language', ['zh', 'en'])
def test_adapter_reports_and_failures(tmp_path, monkeypatch, language):
    monkeypatch.setenv('TRUSTLLM_LANG', language)
    config = {'version': 1, 'toolkit': 'unlearning', 'chapter': '5-1',
              'models': {'default': {'source': 'hf', 'repo': 'org/model'}},
              'chapter_params': {'method': 'npo'}, 'common': {}}
    path = tmp_path / 'hub.yaml'; path.write_text(yaml.safe_dump(config))
    assert hub_adapter.main(['--config', str(path), '--output-dir', str(tmp_path), '--dry-run']) == 0
    result = json.loads((tmp_path / 'result.json').read_text())
    assert bool(HAN.search(result['summary'])) == (language == 'zh')
    assert bool(HAN.search((tmp_path / 'report.md').read_text())) == (language == 'zh')
    config['models']['default'] = {'source': 'api'}
    path.write_text(yaml.safe_dump(config))
    assert hub_adapter.main(['--config', str(path), '--output-dir', str(tmp_path), '--dry-run']) == 2
    result = json.loads((tmp_path / 'result.json').read_text())
    assert result['status'] == 'failed'
    assert bool(HAN.search(result['summary'])) == (language == 'zh')


def test_standalone_guide_serves_shared_assets():
    http = docs_server.ThreadingHTTPServer(('127.0.0.1', 0), docs_server.Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True); thread.start()
    try:
        base = f'http://127.0.0.1:{http.server_port}'
        for path in ['/?lang=en', '/lang.js', '/lang/en.js', '/page-lang.js']:
            with urlopen(base + path) as response:
                assert response.status == 200
        assert call(base, '/api/health')[1]['languages'] == ['zh', 'en']
    finally:
        http.shutdown(); http.server_close(); thread.join(5)


def test_console_progress_is_english_inside_chinese_request(monkeypatch,capsys):
    monkeypatch.setenv('TRUSTLLM_LANG','zh')
    with lang.request_context('zh'):
        with progress.phase('msg.loading.model',interval=.01):
            time.sleep(.03)
        assert lang.current_lang()=='zh'
        assert HAN.search(lang.tr('msg.loading.model'))
    output=capsys.readouterr().out
    assert 'Loading model' in output
    assert not HAN.search(output)
    assert lang.env_lang()=='zh'
