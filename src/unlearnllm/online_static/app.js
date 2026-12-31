'use strict';
const $ = id => document.getElementById(id);
const form = $('config-form');
const storageKey = 'unlearning.training.v1';
const trainingMethods = new Set(['npo', 'ga', 'simnpo', 'me', 'dpo', 'idk', 'rmu']);
let selectedMethod = 'npo';
let tofuMethod = null;
let preferredRetainLoss = 'ce';
let preferredLora = true;
let selectedGpus = new Set();
let outputAuto = true, outputPathKey = '', outputRequest = 0;
function readStorage(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } }
function writeStorage(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* Private browsing still supports training. */ } }
const isEmbedded = Lang.embedded();
const fields = {
  benchmark:'benchmark', muse_corpus:'muse-corpus',
  muse_forget_split:'muse-forget-split', muse_retain_split:'muse-retain-split',
  epochs:'epochs', batch_size:'batch-size', max_steps:'max-steps', learning_rate:'learning-rate',
  gradient_accumulation_steps:'gradient-accumulation', max_length:'max-length',
  lr_scheduler_type:'scheduler', warmup_ratio:'warmup-ratio',
  lora_rank:'lora-rank', lora_alpha:'lora-alpha', lora_dropout:'lora-dropout',
  beta:'beta', gamma:'gamma', refusal_path:'refusal-path', chosen_path:'chosen-path',
  layers:'layers', steering_coeff:'steering-coeff', retain_weight:'retain-weight',
  forget_split:'forget-split', retain_split:'retain-split', output_root:'output-root',
};
let offset = 0, pollJobId = null, connected = false, pending = false, job = {status:'idle'}, models = [];
try { pollJobId = sessionStorage.getItem(trainingJobKey); } catch {}
let refreshSequence = 0;
function trackJob(id) {
  pollJobId = id;
  offset = 0;
  resetLogs();
  try {
    if (id) sessionStorage.setItem(trainingJobKey, id);
    else sessionStorage.removeItem(trainingJobKey);
  } catch {}
}
function chapterParams() {
  return {...($('benchmark').value==='muse'?{muse_source:'huggingface'}:{}), method:selectedMethod, device_map:"auto", gpus:[...selectedGpus], lora:selectedMethod !== 'rmu' && preferredLora, output_auto:outputAuto, retain_loss:selectedMethod === 'rmu' ? 'activation_mse' : preferredRetainLoss, ...Object.fromEntries(Object.entries(fields).filter(([, id]) => !$(id).matches(':disabled')).map(([key, id]) =>
    [key, $(id).type === 'number' ? Number($(id).value) : $(id).value.trim()]))};
}
function entry() {
  return $('model-source').value === 'local' ? {source:'local_path', path:$('model').value.trim()} : {source:'hf', repo:$('model').value.trim()};
}
function payload() {
  return {lang:lang(), ...chapterParams(), update:selectedMethod === 'rmu' ? 'native_local' : preferredLora ? 'lora' : 'full', model:$('model').value.trim(), model_source:$('model-source').value,
    device:$('device').value, dtype:$('device-field').hidden ? $('dtype').value : 'float32', seed:Number($('seed').value), evaluation:false};
}
// The Hub requests the current form when exporting; never reconstruct it from
// cached manifests, persisted values or partial parameter-change messages.
window.addEventListener('message', async event => {
  if(window.parent===window || event.source!==window.parent || event.origin!==location.origin ||
     event.data?.type!=='unlearning-request-snapshot' || typeof event.data.requestId!=='string')return;
  const reply={type:'unlearning-training-snapshot',requestId:event.data.requestId};
  if(!form.checkValidity()) {
    const invalid=form.querySelector('input:invalid,select:invalid');
    if(invalid?.closest('#environment-panel'))$('environment-panel').open=true;
    form.reportValidity();
    reply.error=t("ui.some.training.parameters.are.missing.or.invalid.correct.them");
  } else {
    try {
      reply.config=(await request('api/train/paths',payload())).hub_config;
    } catch(error) { reply.error=error.message; }
  }
  window.parent.postMessage(reply,location.origin);
});
let validationKey = null;
function preview() {
  updateOutputPath();
  const p = payload();
  if (validationKey && validationKey !== configKey(p)) {
    validationKey = null;
    $('action-message').textContent = '';
    showError();
  }
  $('preview').textContent = JSON.stringify(p, null, 2);
  // Keep inactive inputs for later method switches, but omit them from requests.
  const saved = Object.fromEntries(Object.entries(fields).map(([key, id]) => [key, $(id).value]));
  writeStorage(storageKey, {...p, ...saved, retain_loss:preferredRetainLoss, lora:preferredLora, training_ui_version:2});
  const env = {device:p.device, dtype:p.dtype, seed:p.seed};
  const modelEntries = {default:entry()};
  writeStorage('envcard.unlearning.v1', {env, roles:{default:{entry:modelEntries.default}}, collapsed:!$('environment-panel').open});
  if (isEmbedded) publishHub(p);
}
let hubPreviewSequence=0;
function publishHub(p) {
  const sequence=++hubPreviewSequence, encoded=JSON.stringify(p);
  request('api/train/paths',p).then(result=>{
    if(sequence!==hubPreviewSequence || encoded!==JSON.stringify(payload()))return;
    const config=result.hub_config;
    if(!config)return;
    const env=config.common, modelEntries=config.models;
    writeStorage('hub.env.unlearning.v1', {env,roles:{default:{entry:modelEntries.default}}});
    window.parent.postMessage({type:'trustllm-hub-env',common:env,models:modelEntries},location.origin);
    window.parent.postMessage({type:'trustllm-hub-params',chapter_params:config.chapter_params},location.origin);
  }).catch(()=>{});
}
function updateOutputPath() {
  $('reset-output').hidden = outputAuto;
  if(!outputAuto)return;
  const key=JSON.stringify([$('model-source').value,$('model').value.trim(),selectedMethod]);
  if(key===outputPathKey)return;
  outputPathKey=key;
  const sequence=++outputRequest;
  $('output-root').value='';
  if(!$('model').value.trim())return;
  request('api/train/paths',payload()).then(result=>{
    if(sequence!==outputRequest || !outputAuto || key!==outputPathKey)return;
    $('output-root').value=result.output_dir;
    preview();
  }).catch(()=>{ if(sequence===outputRequest)outputPathKey=''; });
}
$('reset-output').onclick=()=>{ outputAuto=true; outputPathKey=''; preview(); };
function controls() {
  const busy = ['running', 'stopping'].includes(job.status);
  $('start').disabled = !connected || pending || busy;
  $('validate').disabled = !connected || pending || busy;
  $('stop').disabled = !connected || pending || job.status !== 'running';
  const reset=document.getElementById('standalone-reset');if(reset)reset.disabled=busy||pending;
}
function showError(message='') { $('action-error').textContent = message; $('action-error').hidden = !message; }
function status(current) {
  job = current;
  const labels = {idle:t("ui.not.started"), running:t("ui.running"), stopping:t("ui.stopping"), succeeded:t("ui.training.complete"), failed:t("ui.training.failed"), stopped:t("ui.stopped")};
  const label = labels[job.status] || job.status;
  $('run-state').dataset.state = job.status;
  $('run-state').querySelector('strong').textContent = label;
  $('run-state').querySelector('small').textContent = job.return_code == null ? '' : `exit ${job.return_code}`;
  $('header-status').textContent = t("ui.connected.to.the.service");
  $('log-kicker').textContent = job.status.toUpperCase();
  $('job-id').textContent = job.id || '';
  $('result-text').textContent = job.id ? label : '';
  $('run-details').hidden = !job.id;
  $('result-job').textContent = job.id || '—';
  $('result-config').textContent = job.config_path || '—';
  $('result-output').textContent = job.output_dir || '—';
  $('result-duration').textContent = job.started_at ? `${Math.max(0, Math.round((job.finished_at || Date.now()/1000) - job.started_at))}${t("ui.sec")}` : '—';
  controls();
}
async function request(path, body) {
  const response = await apiFetch(path, body === undefined ? {cache:'no-store'} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || `HTTP ${response.status}`);
  return result;
}
let visibleLogLines = [], progressLineIndexes = new Map();
function resetLogs() {
  visibleLogLines=[];progressLineIndexes=new Map();$('logs').textContent='';
}
function appendLogs(lines) {
  for(const raw of lines) {
    const line=raw.replace(/\x1b\[[0-?]*[ -/]*[@-~]/g,'').trimEnd();
    if(!line.trim())continue;
    if(line.startsWith('[phase]'))progressLineIndexes.clear();
    const training=line.match(/^\[progress\/([^\]]+)\]/);
    const bar=line.match(/^\s*(?:(.+?):\s*)?\d{1,3}%\|/);
    const key=training ? `stage:${training[1]}` : bar ? `bar:${bar[1]?.trim() || 'default'}` : null;
    if(key && progressLineIndexes.has(key))visibleLogLines[progressLineIndexes.get(key)]=line;
    else {if(key)progressLineIndexes.set(key,visibleLogLines.length);visibleLogLines.push(line);}
  }
  if(visibleLogLines.length>2000) {visibleLogLines=visibleLogLines.slice(-2000);progressLineIndexes.clear();}
  $('logs').textContent=visibleLogLines.join('\n')+'\n';
  $('logs').scrollTop=$('logs').scrollHeight;
}
async function refresh() {
  const sequence = ++refreshSequence;
  const id = pollJobId;
  try {
    if (!id) {
      await request('api/health');
      if (sequence !== refreshSequence) return;
      connected = true;
      status(job);
      return;
    }
    const query = 'job_id=' + encodeURIComponent(id);
    const current = await request('api/train/status?' + query);
    if (sequence !== refreshSequence) return;
    connected = true;
    if (current.id !== id) {
      trackJob(null);
      status({status:'idle'});
      return;
    }
    status(current);
    const logs = await request(`api/train/logs?offset=${offset}&${query}`);
    if (sequence !== refreshSequence || logs.job_id !== id) return;
    if(logs.lines?.length)appendLogs(logs.lines);
    offset = logs.next_offset ?? offset;
    if (['succeeded','failed','stopped'].includes(current.status)) pollJobId = null;
  } catch (error) {
    if (sequence !== refreshSequence) return;
    connected = false;
    $('header-status').textContent = `${t("ui.connection.lost.retrying")}${error.message}`;
    controls();
  }
}
function configKey(config) {
  return JSON.stringify(config.output_auto ? {...config, output_root: undefined} : config);
}
function showValidation(result) {
  const message = $('action-message');
  message.textContent = result.valid ? t("ui.configuration.valid.you.can.start.training") : t("ui.configuration.validation.failed");
  message.classList.toggle('check-failed', !result.valid);
  for (const check of result.checks || []) {
    const line = document.createElement('span');
    line.className = check.ok ? 'check-ok' : 'check-failed';
    line.textContent = `${check.ok ? '✓' : '✗'} ${check.name}`;
    message.append(line);
  }
}
async function act(action) {
  if (action === 'stop' && (!pollJobId || job.id !== pollJobId || job.status !== 'running')) return;
  if (action !== 'stop' && !form.checkValidity()) {
    const invalid = form.querySelector(':invalid');
    if (invalid?.closest('#environment-panel')) $('environment-panel').open = true;
    form.reportValidity(); return;
  }
  pending = true; controls(); showError(); $('action-message').textContent = '';
  validationKey = null;
  try {
    preview();
    const config = action === 'stop' ? {job_id:pollJobId} : payload();
    if (action === 'validate') validationKey = configKey(config);
    const result = await request(`api/train/${action}`, config);
    if (action === 'validate') {
      if (validationKey) showValidation(result);
    } else {
      if (action === 'start') trackJob(result.id);
      if (result.id === pollJobId) status(result);
      await refresh();
    }
  } catch (error) {
    if (action !== 'validate' || validationKey) showError(error.message);
  }
  finally { pending = false; controls(); }
}
function selectValue(id, value) {
  if (value == null) return;
  const element = $(id);
  const previous = element.value;
  element.value = value;
  if (element.tagName === 'SELECT' && element.selectedIndex < 0) element.value = previous;
}
function initialize() {
  const saved = readStorage(storageKey);
  if (saved && typeof saved === 'object') {
    outputAuto = saved.output_auto ?? !saved.output_root;
    if (saved.retain_weight == null && saved.method === 'rmu' && saved.rmu_alpha != null) saved.retain_weight = saved.rmu_alpha;
    if(Array.isArray(saved.gpus)) selectedGpus=new Set(saved.gpus.filter(value=>Number.isInteger(value)&&value>=0));
    if(saved.training_ui_version!==2) {delete saved.max_steps;delete saved.learning_rate;}
    if (typeof saved.lora === 'boolean') preferredLora = saved.lora;
    if (trainingMethods.has(saved.method)) selectedMethod = saved.method;
    if (['ce','kl','none'].includes(saved.retain_loss)) preferredRetainLoss = saved.retain_loss;
    for (const [key, id] of Object.entries(fields)) selectValue(id, saved[key]);
    for (const [key, id] of Object.entries({model:'model', model_source:'model-source', seed:'seed', device:'device'})) selectValue(id, saved[key]);
  }
  const envState = readStorage('envcard.unlearning.v1');
  if (envState?.collapsed) $('environment-panel').open = false;
  if (isEmbedded) {
    const common = readStorage('hub.common.v1') || {};
    if (!saved?.device) selectValue('device', common.preferMps ? 'mps' : common.device);
    // Match alignment: start with a local checkpoint and inherit local overview paths.
    $('model-source').value = 'local'; $('model').value = '';
    if (common.model?.source === 'local_path' && common.model.path) { $('model-source').value = 'local'; $('model').value = common.model.path; }
    selectValue('seed', common.seed ?? 0);
  }
  modelSource(); renderBenchmark(); renderMethod(); preview();
}
function renderBenchmark() {
  const muse=$('benchmark').value==='muse';
  $('tofu-data').hidden=$('tofu-data').disabled=muse;
  $('muse-data').hidden=$('muse-data').disabled=!muse;
  for(const button of document.querySelectorAll('[data-method]')) {
    button.disabled=muse && ['dpo','idk'].includes(button.dataset.method);
    button.title=button.disabled?t("ui.this.method.does.not.support.muse.raw.text"):'';
  }
  if(muse && ['dpo','idk'].includes(selectedMethod)) {tofuMethod=selectedMethod;selectedMethod='npo';}
  else if(!muse && tofuMethod) {selectedMethod=tofuMethod;tofuMethod=null;}
}
function renderMethod() {
  const rmu = selectedMethod === 'rmu';
  $('retain-loss').disabled = false;
  $('retain-weight').disabled = !rmu && preferredRetainLoss==='none';
  for (const button of document.querySelectorAll('[data-retain-loss]')) {
    const fixed = button.dataset.retainLoss === 'activation_mse';
    button.hidden = fixed ? !rmu : rmu;
    button.disabled=fixed;
    const active = button.dataset.retainLoss === (rmu ? 'activation_mse' : preferredRetainLoss);
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  }
  for (const button of document.querySelectorAll('[data-method]')) {
    const active = button.dataset.method === selectedMethod;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  }
  $('forget-parameters-empty').hidden = !['ga','me'].includes(selectedMethod);
  $('method-label').textContent = selectedMethod === 'simnpo' ? 'SimNPO' : selectedMethod.toUpperCase();
  $('lora').disabled = rmu;
  $('lora').checked = !rmu && preferredLora;
  $('lora-settings').hidden = $('lora-settings').disabled = rmu || !preferredLora;
  for (const fieldset of document.querySelectorAll('[data-methods]')) {
    const active = fieldset.dataset.methods.split(' ').includes(selectedMethod);
    fieldset.hidden = fieldset.disabled = !active;
  }
}
for (const button of document.querySelectorAll('[data-retain-loss]')) {
  button.addEventListener('click', () => {
    if (selectedMethod === 'rmu') return;
    if(!['ce','kl','none'].includes(button.dataset.retainLoss))return;
    preferredRetainLoss=button.dataset.retainLoss;
    renderMethod(); preview();
  });
}
for (const button of document.querySelectorAll('[data-method]')) {
  button.addEventListener('click', () => { if(button.disabled)return; tofuMethod=null; selectedMethod = button.dataset.method; renderMethod(); preview(); });
}
function modelSource() {
  const local = $('model-source').value === 'local';
  $('model-label').textContent = local ? t("ui.local.checkpoint.enter.a.path.or.select.from.the.list") : t("ui.hugging.face.model.id");
  $('model').placeholder = local ? './models/tofu_ft_llama2-7b' : 'locuslab/tofu_ft_llama2-7b';
  $('model-options-toggle').hidden = !local;
  $('model-options').hidden = true;
  $('model-options-toggle').setAttribute('aria-expanded', 'false');
}
function renderModels() {
  const box = $('model-options'); box.replaceChildren();
  for (const model of models) {
    const button = document.createElement('button'); button.type = 'button'; button.className = 'model-option';
    const title = document.createElement('strong'); title.textContent = model.name;
    const path = document.createElement('span'); path.textContent = model.path;
    button.append(title, path);
    button.onclick = () => { $('model').value = model.path; modelSource(); preview(); };
    box.append(button);
  }
  if (!box.children.length) box.textContent = t("ui.no.local.models.available.enter.a.path.directly");
}
async function loadModels() {
  for (const url of isEmbedded ? ['../../api/models/local', 'api/models/local'] : ['api/models/local']) {
    try { const result = await request(url); if (Array.isArray(result)) { models = result; renderModels(); return; } } catch { /* Try the chapter endpoint. */ }
  }
}
async function populateDevices() {
  const box=$('gpu-list');
  const status=$('device-status');
  $('refresh-gpus').disabled=true;
  try {
    const devices=await request('api/gpus?inventory=1');
    const gpus=Array.isArray(devices) ? devices : devices.gpus;
    if(!Array.isArray(gpus) || devices.warning)throw Error();
    const previous=selectedGpus.size;
    const visible=new Set(gpus.map(gpu=>Number(gpu.index)));
    selectedGpus=new Set([...selectedGpus].filter(index=>visible.has(index)));
    box.replaceChildren();
    for (const gpu of gpus) {
      const label=document.createElement('label');label.className='gpu-card';
      const input=document.createElement('input');input.type='checkbox';input.value=gpu.index;
      input.checked=selectedGpus.has(Number(gpu.index));label.classList.toggle('selected',input.checked);
      const text=document.createElement('span'), title=document.createElement('b'), info=document.createElement('small');
      title.textContent=`GPU ${gpu.index} · ${gpu.name}`;
      info.textContent=`${t("ui.free")}${gpu.memory_free_mb ?? '—'} / ${gpu.memory_total_mb ?? '—'}${t("ui.mib.utilization")}${gpu.utilization_gpu ?? '—'}%`;
      text.append(title,info);label.append(input,text);box.append(label);
      input.addEventListener('change',()=>{
        if(input.checked)selectedGpus.add(Number(input.value));else selectedGpus.delete(Number(input.value));
        label.classList.toggle('selected',input.checked);preview();
      });
    }
    $('gpu-hint').hidden=!gpus.length;
    const device=$('device');
    $('device-field').hidden=!!gpus.length;
    device.options[0].textContent=devices.mps ? 'auto (Apple GPU)' : 'auto';
    const mps=device.querySelector('[value="mps"]');
    mps.hidden=mps.disabled=!devices.mps;
    if(gpus.length || (!devices.mps && device.value==='mps'))device.value='auto';
    status.textContent=!gpus.length ? t(devices.mps ? 'devices.apple' : devices.cuda_disabled ? 'devices.disabled' : 'devices.cpu')
      : previous > selectedGpus.size ? t('devices.removed') : '';
    status.hidden=!status.textContent;
    preview();
  } catch {
    box.querySelector('.empty-state')?.remove();
    status.hidden=false;
    status.textContent=t('devices.failed');
  }
  finally {$('refresh-gpus').disabled=false;}
}
$('refresh-gpus').onclick=populateDevices;
form.addEventListener('submit', event => event.preventDefault());
form.addEventListener('input', event => { if(event.target.id==='output-root') { outputAuto=!$('output-root').value.trim(); outputPathKey=''; } preview(); if (event.target.id === 'model' && !$('model-options').hidden) renderModels(); });
form.addEventListener('change', event => {
  if(['benchmark','muse-corpus'].includes(event.target.id)) {renderBenchmark();renderMethod();}
  if(event.target.id==='lora') { preferredLora=$('lora').checked; renderMethod(); }
  if(event.target.id==='output-root') { outputAuto=!$('output-root').value.trim(); outputPathKey=''; }
  if (event.target.id === 'forget-split') $('retain-split').value = {forget01:'retain99', forget05:'retain95', forget10:'retain90'}[$('forget-split').value];
  if (event.target.id === 'model-source') modelSource();
  preview();
});
$('environment-panel').addEventListener('toggle', preview);
$('model-options-toggle').onclick = () => { renderModels(); $('model-options').hidden = !$('model-options').hidden; $('model-options-toggle').setAttribute('aria-expanded', String(!$('model-options').hidden)); };
document.addEventListener('click', event => {
  if (!$('model-field').contains(event.target)) { $('model-options').hidden=true; $('model-options-toggle').setAttribute('aria-expanded','false'); }
});
$('model-field').addEventListener('keydown', event => { if (event.key === 'Escape') { modelSource(); $('model').focus(); } });
for (const action of ['validate', 'start', 'stop']) $(action).onclick = () => act(action);
$('clear').onclick = resetLogs;
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText($('preview').textContent); $('action-message').classList.remove('check-failed'); $('action-message').textContent = t("ui.configuration.copied"); }
  catch { showError(t("ui.clipboard.access.is.unavailable.copy.the.configuration.manua")); }
};
initialize(); loadModels(); populateDevices();
(async function poll() { await refresh(); setTimeout(poll, 1200); })();
