from unlearning_toolkit.online_server import build_training_config


def test_online_config_builds_unlearning_train_config():
    config = build_training_config(
        {
            "benchmark": "tofu",
            "method": "npo",
            "model": "/tmp/model",
            "gpus": [0, 1],
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.03,
            "evaluation": True,
        },
        "abc123",
    )

    assert config["method"]["name"] == "npo"
    assert config["training"]["lr_scheduler_type"] == "cosine"
    assert config["training"]["warmup_ratio"] == 0.03
    assert config["evaluation"]["after_training"] is True
    assert config["experiment"]["name"] == "online_abc123"


def test_online_rmu_config_uses_native_local():
    config = build_training_config(
        {"benchmark": "tofu", "method": "rmu", "model": "/tmp/model", "layers": [6, 7, 8]},
        "rmu123",
    )
    assert config["update"]["mode"] == "native_local"
    assert config["update"]["rmu"]["layers"] == [6, 7, 8]


def test_training_defaults_are_auto_and_do_not_evaluate():
    config = build_training_config({"model":"org/model", "model_source":"huggingface"}, "one")
    assert config["model"]["device"] == config["model"]["device_map"] == "auto"
    assert config["model"]["dtype"] == "bfloat16"
    assert config["training"]["mixed_precision"] == "bf16"
    assert config["training"]["seed"] == 0
    assert config["evaluation"] == {"enabled": False, "after_training": False}
    again = build_training_config({"model":"org/model", "model_source":"huggingface"}, "two")
    assert config["output"]["root"] == again["output"]["root"]
    assert config["output"]["root"].endswith("/models/org/model/unlearn/npo")


import pytest


@pytest.mark.parametrize('settings', [
    {'method':'unknown'}, {'method':'npo','beta':0}, {'method':'dpo','beta':float('nan')},
    {'method':'simnpo','gamma':float('inf')}, {'method':'rmu','layers':'5,,7'},
    {'method':'rmu','layers':'7,5'}, {'method':'rmu','layers':'5,5'},
    {'method':'rmu','layers':'-1,2'}, {'method':'rmu','layers':[1.5]},
    {'method':'rmu','steering_coeff':-1}, {'method':'rmu','steering_coeff':float('nan')},
])
def test_invalid_method_settings_fail_before_launch(settings):
    with pytest.raises(ValueError):
        build_training_config({'model':'org/model', **settings}, 'invalid')


def test_rmu_ignores_inactive_lora_and_preference_fields():
    config = build_training_config({'model':'org/model','method':'rmu',
                                    'lora_rank':'', 'beta':'', 'chosen_path':'missing'}, 'rmu')
    assert config['update']['mode'] == 'native_local'
    assert 'lora' not in config['update']
    assert config['method']['name'] == 'rmu'
    assert config['method']['objective']['retain'] == [{'name':'activation_mse','weight':1.0}]


def test_supervision_paths_resolve_against_toolkit_root():
    from unlearning_toolkit.training_config import ROOT
    for method, key in [('idk','refusal_path'), ('dpo','chosen_path')]:
        config = build_training_config({'model':'org/model','method':method,key:'configs/data/idk_refusals.jsonl'}, 'test')
        expected = str(ROOT / 'configs/data/idk_refusals.jsonl')
        value = config['method']['refusal']['path'] if method == 'idk' else config['method']['preference']['chosen']['path']
        assert value == expected


def test_start_rejects_missing_refusal_before_spawning(tmp_path, monkeypatch):
    from unlearning_toolkit import online_server

    monkeypatch.setattr(online_server, 'ROOT', tmp_path)
    def unexpected_spawn(*args, **kwargs):
        pytest.fail('Invalid supervision data must fail before spawning a worker')
    monkeypatch.setattr(online_server.subprocess, 'Popen', unexpected_spawn)
    manager = online_server.TrainingManager()
    with pytest.raises(FileNotFoundError):
        manager.start({'model':'org/model', 'model_source':'huggingface', 'method':'idk',
                       'refusal_path':str(tmp_path/'missing.jsonl')})
    assert manager.process is None


def test_retain_loss_default_validation_and_rmu_override():
    base = {'model':'org/model', 'method':'ga'}
    default = build_training_config(base, 'ce')
    assert default['method']['objective']['retain'] == [{'name':'ce','weight':1.0}]
    assert default['model']['reference']['mode'] == 'none'
    kl = build_training_config({**base, 'retain_loss':'kl'}, 'kl')
    assert kl['method']['objective']['retain'] == [{'name':'kl','weight':1.0}]
    assert kl['model']['reference']['mode'] == 'initial_model'
    with pytest.raises(ValueError, match='retain_loss'):
        build_training_config({**base, 'retain_loss':'activation_mse'}, 'invalid')
    with pytest.raises(ValueError, match='RMU retain_loss'):
        build_training_config({**base, 'method':'rmu', 'retain_loss':'kl'}, 'rmu')
    rmu = build_training_config({**base, 'method':'rmu'}, 'rmu')
    from unlearning_toolkit.config import resolve_experiment
    assert resolve_experiment(rmu).objective.retain[0].name == 'activation_mse'


def test_output_directory_is_exact_model_method_path(tmp_path):
    from unlearning_toolkit.config import resolve_experiment
    from unlearning_toolkit.hub_adapter import build_experiment_config

    model = tmp_path/'model'
    payload = {'model':str(model), 'model_source':'local', 'method':'ga'}
    config = build_training_config(payload, 'first')
    assert config['output']['root'] == str(model/'unlearn'/'ga')
    assert resolve_experiment(config).output_dir == str(model/'unlearn'/'ga')
    hub = build_experiment_config({'toolkit':'unlearning','chapter':'5-1',
                                  'models':{'default':{'source':'local_path','path':str(model)}},
                                  'chapter_params':{'method':'ga'}}, tmp_path/'hub')
    assert hub['output'] == config['output']
    changed = build_training_config({**payload,'method':'idk','output_auto':True,'output_root':'stale'}, 'second')
    assert changed['output']['root'] == str(model/'unlearn'/'idk')
    custom = build_training_config({**payload,'output_root':str(tmp_path/'custom'),'output_auto':False}, 'custom')
    assert resolve_experiment(custom).output_dir == str(tmp_path/'custom')
    (model/'unlearn'/'ga').mkdir(parents=True)
    marker=model/'unlearn'/'ga'/'keep.txt';marker.write_text('existing')
    with pytest.raises(FileExistsError):
        resolve_experiment(config)
    assert marker.read_text()=='existing'
    with pytest.raises(ValueError,match='base model'):
        build_training_config({**payload,'output_root':str(model)}, 'invalid')


@pytest.mark.parametrize('method', ['ga','npo','simnpo','me','dpo','idk','rmu'])
def test_full_update_selection_matches_hub(tmp_path, method):
    from unlearning_toolkit.hub_adapter import build_experiment_config
    params={'method':method,'lora':False,'lora_rank':'','lora_alpha':'','lora_dropout':''}
    config=build_training_config({'model':'org/model','model_source':'huggingface',**params}, 'test')
    assert config['update']['mode'] == ('native_local' if method=='rmu' else 'full')
    assert 'lora' not in config['update']
    hub=build_experiment_config({'toolkit':'unlearning','chapter':'5-1',
                                'models':{'default':{'source':'hf','repo':'org/model'}},
                                'chapter_params':params},tmp_path)
    assert hub['update']==config['update']


@pytest.mark.parametrize('alpha', [-1, float('nan'), float('inf')])
def test_invalid_rmu_alpha_rejected(alpha):
    with pytest.raises(ValueError, match='rmu_alpha'):
        build_training_config({'model':'org/model','method':'rmu','rmu_alpha':alpha}, 'invalid')


def test_rmu_alpha_zero_keeps_fixed_retain_loss():
    config=build_training_config({'model':'org/model','method':'rmu','rmu_alpha':0}, 'zero')
    assert config['method']['objective']['retain'] == [{'name':'activation_mse','weight':0.0}]


@pytest.mark.parametrize('method', ['ga','npo','simnpo','me','dpo','idk','rmu'])
@pytest.mark.parametrize('value', [-1, float('inf'), float('nan')])
def test_invalid_retain_strength_is_rejected(method, value):
    with pytest.raises(ValueError, match='retain_weight'):
        build_training_config({'model':'org/model','method':method,'retain_weight':value}, 'invalid')


@pytest.mark.parametrize('method', ['ga','npo','simnpo','me','dpo','idk','rmu'])
def test_retain_strength_can_be_zero(method):
    config=build_training_config({'model':'org/model','method':method,'retain_weight':0}, 'zero')
    assert config['method']['objective']['retain'][0]['weight'] == 0


def test_unified_retain_weight_overrides_legacy_rmu_alpha():
    config=build_training_config({'model':'org/model','method':'rmu','rmu_alpha':3,'retain_weight':2}, 'compat')
    assert config['method']['objective']['retain'][0]['weight'] == 2


def test_gpu_selection_and_auto_map_match_hub(tmp_path):
    from unlearning_toolkit.hub_adapter import build_experiment_config
    params={'gpus':[1,3],'device_map':'auto','epochs':0.5}
    config=build_training_config({'model':'org/model','model_source':'huggingface',**params},'job')
    hub=build_experiment_config({'toolkit':'unlearning','chapter':'5-1',
                                'models':{'default':{'source':'hf','repo':'org/model'}},
                                'chapter_params':params},tmp_path)
    assert hub['model']==config['model']
    assert hub['training']==config['training']
    assert config['model']['visible_devices']==[1,3]
    assert config['model']['device_map']=='auto'
    assert config['training']['max_steps']==0
    assert config['training']['learning_rate']==2e-5


def test_progress_pipe_streams_carriage_returns_before_exit(tmp_path):
    import subprocess, sys, threading
    from unlearning_toolkit.online_server import TrainingManager
    manager=TrainingManager()
    process=subprocess.Popen([sys.executable,'-u','-c',
        "import sys; print('[阶段] 加载'); sys.stdout.write('download: 10%|x|\\rdownload: 50%|xx|\\r'); sys.stdout.flush(); input(); print('[完成] done')"],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    manager.job={'id':'stream','status':'running'};manager.process=process
    reader=threading.Thread(target=manager._read,args=(process,tmp_path/'log.txt'),daemon=True);reader.start()
    try:
        import time
        deadline=time.monotonic()+5
        while len(manager.get_logs(0)['lines'])<2 and time.monotonic()<deadline:time.sleep(.02)
        first=manager.get_logs(0)
        assert process.poll() is None
        assert '[阶段] 加载' in first['lines']
        assert any('10%' in line for line in first['lines'])
        process.stdin.write('\n');process.stdin.flush();reader.join(timeout=5)
        assert not reader.is_alive()
        rest=manager.get_logs(first['next_offset'])
        assert any('50%' in line for line in rest['lines'])
        assert manager.status()['status']=='succeeded'
    finally:
        if process.poll() is None:process.kill()
        process.wait()


def test_log_offsets_keep_advancing_after_buffer_rollover(tmp_path):
    import io
    from types import SimpleNamespace
    from unlearning_toolkit.online_server import TrainingManager
    manager=TrainingManager()
    process=SimpleNamespace(stdout=io.StringIO(''.join(f'line {i}\n' for i in range(10005))),wait=lambda:0)
    manager.process=process;manager.job={'id':'many','status':'running'}
    manager._read(process,tmp_path/'log.txt')
    response=manager.get_logs(10000)
    assert response['next_offset']==10005
    assert response['lines']==[f'line {i}' for i in range(10000,10005)]
    assert manager.get_logs(0)['offset']==5
    assert manager.get_logs(0)['job_id']=='many'
