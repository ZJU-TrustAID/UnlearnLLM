// NODE_PATH must include puppeteer. Point UNLEARNING_TEST_URL at a test server.
// Training APIs are mocked; validation uses the actual server without loading weights.
const {launch} = require('puppeteer');
const assert = require('node:assert/strict');
const path = require('node:path');
const toolkitRoot=path.resolve(__dirname,'..');
function expectedParams(submitted){
  const expected={...submitted};
  for(const key of ['lang','update','model','model_source','device','dtype','seed','evaluation'])delete expected[key];
  for(const key of ['output_root','refusal_path','chosen_path','muse_data_root']){
    if(expected[key])expected[key]=path.resolve(toolkitRoot,expected[key]);
  }
  return expected;
}
const base = process.env.UNLEARNING_TEST_URL || 'http://127.0.0.1:18793';
(async () => {
  const browser = await launch({headless:true, executablePath:process.env.CHROMIUM_PATH, args:['--no-sandbox']});
  try {
    for (const [language, embedded] of ['zh', 'en'].flatMap(language => [false, true].map(embedded => [language, embedded]))) {
      const page = await browser.newPage();
      const errors = [];
      let submitted, state = {id:'other-job', status:embedded?'running':'failed'}, logReads=0, starts=0;
      page.on('pageerror', e => errors.push(e.message));
      await page.setViewport({width:1280, height:1100});
      await page.evaluateOnNewDocument(({embedded, language}) => {
        if (window.parent === window && !sessionStorage.getItem('unlearning-test-initialized')) {
          sessionStorage.setItem('unlearning-test-initialized', '1');
          localStorage.clear();
          localStorage.setItem(embedded ? 'hub.lang.v1' : 'lang.unlearning.v1', language);
          if (embedded) localStorage.setItem('hub.common.v1', JSON.stringify({model:{source:'hf', repo:'locuslab/tofu_ft_llama2-7b'}, device:'auto', dtype:'auto', seed:23}));
        }
      }, {embedded, language});
      await page.setRequestInterception(true);
      page.on('request', async req => {
        try {
          const url = new URL(req.url());
          const path = url.pathname.replace('/proxy/unlearning', '');
          const reply = data => req.respond({status:200, contentType:'application/json', body:JSON.stringify(data)});
          if (path === '/host') return req.respond({status:200, contentType:'text/html', body:'<script>window.messages=[];addEventListener("message",e=>messages.push(e.data));</script><iframe id="chapter-iframe" style="width:100%;height:2000px;border:0" src="/proxy/unlearning/"></iframe>'});
          if (path === '/api/train/status') return reply(state);
          if (path === '/api/train/logs') {
            logReads++;
            assert.equal(url.searchParams.get('job_id'),state.id);
            return reply({job_id:state.id,lines:url.searchParams.get('offset')==='0'?[state.id+' log']:[],next_offset:1});
          }
          if (path === '/api/models/local') return reply([{name:'Local TOFU', path:'/models/tofu'}, {name:'Qwen local', path:'/models/qwen'}]);
          if (path === '/api/gpus') return reply([{index:0,name:'Test GPU',memory_free_mb:20000}]);
          if (path === '/api/train/start') {
            if(state.status==='running')return req.respond({status:400,contentType:'application/json',body:JSON.stringify({error:'busy'})});
            submitted = JSON.parse(req.postData());
            state = {id:'browser-test-'+(++starts), status:'running', started_at:Date.now()/1000, output_dir:'/tmp/test-output', config_path:'/tmp/test.yaml'};
            return reply(state);
          }
          if (path === '/api/train/stop') {
            assert.equal(JSON.parse(req.postData()).job_id,state.id);
            state = {...state, status:'stopped', return_code:-15}; return reply(state);
          }
          if (url.pathname.startsWith('/proxy/unlearning')) {
            const response = await fetch(base + path + url.search, {method:req.method(), ...(req.postData() ? {body:req.postData(), headers:{'Content-Type':'application/json', 'X-TrustLLM-Lang':language}} : {})});
            return req.respond({status:response.status, contentType:response.headers.get('content-type'), body:Buffer.from(await response.arrayBuffer())});
          }
          return req.continue();
        } catch (error) { errors.push(error.message); if (!req.isInterceptResolutionHandled()) await req.abort(); }
      });
      await page.goto(base + (embedded ? '/host' : '/'));
      if (embedded) await page.waitForFunction(() => document.querySelector('iframe').contentDocument.querySelector('#start'));
      const frame = embedded ? page.frames().find(f => f.url().includes('/proxy/unlearning/')) : page.mainFrame();
      await frame.waitForFunction(() => !document.querySelector('#start').disabled);
      assert.equal(await frame.$eval('#run-state',element=>element.dataset.state),'idle');
      assert.equal(await frame.$eval('#stop',element=>element.disabled),true);
      assert.equal(await frame.$eval('#logs',element=>element.textContent),'');
      assert.equal(await frame.$eval('#result-text',element=>element.textContent),'');
      assert.equal(logReads,0);
      assert.equal(await frame.$eval('.panel-title', el=>el.textContent), language === 'en' ? 'Environment Configuration' : '环境配置');
      assert.equal(await frame.$('#lang-toggle') !== null, !embedded);
      const value = id => frame.$eval('#'+id, el=>el.value);
      assert.equal(await value('model-source'), 'local');
      assert.equal(await value('model'), '');
      await frame.select('#model-source', 'huggingface');
      await frame.$eval('#model', el=>{el.value='locuslab/tofu_ft_llama2-7b';el.dispatchEvent(new Event('input',{bubbles:true}));});
      if(embedded){
        await frame.click('#start');
        await frame.waitForFunction(()=>document.querySelector('#action-error').textContent==='busy');
        assert.equal(await frame.$eval('#stop',element=>element.disabled),true);
        assert.equal(await frame.$eval('#job-id',element=>element.textContent),'');
        assert.equal(logReads,0);
      }
      state = {status:'idle'};
      assert.equal(await value('device'), 'auto');
      assert.equal(await value('dtype'), 'bfloat16');
      assert.equal(await frame.$eval('#lora',el=>el.checked),true);
      assert.equal(await frame.$eval('#lora-settings',el=>!!el.closest('.common-parameters-panel')),true);
      assert.equal(await frame.$eval('[data-retain-loss][aria-pressed="true"]',el=>el.dataset.retainLoss),'ce');
      await frame.click('[data-retain-loss="kl"]');
      assert.equal(await frame.$('#evaluation'), null);
      assert.equal(await value('seed'), embedded ? '23' : '0');
      await frame.waitForSelector('#gpu-list input');
      assert.equal(await frame.$eval('#gpu-list input',el=>el.checked),false);
      await frame.click('#gpu-list input');
      await frame.waitForFunction(()=>document.querySelector('#output-root').value.endsWith('/models/locuslab/tofu_ft_llama2-7b/unlearn/npo'));
      await frame.select('#model-source','local');
      await frame.$eval('#model',el=>{el.value='./models/relative-base';el.dispatchEvent(new Event('input',{bubbles:true}));});
      await frame.waitForFunction(expected=>document.querySelector('#output-root').value===expected,
        {},path.join(toolkitRoot,'models/relative-base/unlearn/npo'));
      if(embedded){
        await page.waitForFunction(expected=>messages.some(m=>m.type==='trustllm-hub-env'&&m.models.default.path===expected),
          {},path.join(toolkitRoot,'models/relative-base'));
        assert(!(await page.evaluate(()=>messages)).some(m=>m.type==='trustllm-hub-env'&&m.models.default.path==='./models/relative-base'));
        await page.evaluate(()=>document.querySelector('iframe').contentWindow.postMessage({type:'unlearning-request-snapshot',requestId:'relative-path-check'},location.origin));
        await page.waitForFunction(()=>messages.some(m=>m.requestId==='relative-path-check'));
        const exported=await page.evaluate(()=>messages.find(m=>m.requestId==='relative-path-check'));
        assert.equal(exported.config.models.default.path,path.join(toolkitRoot,'models/relative-base'));
      }
      await frame.$eval('#model',el=>{el.value='/tmp/unlearning-base';el.dispatchEvent(new Event('input',{bubbles:true}));});
      await frame.waitForFunction(()=>document.querySelector('#output-root').value==='/tmp/unlearning-base/unlearn/npo');
      await frame.click('[data-method="ga"]');
      await frame.waitForFunction(()=>document.querySelector('#output-root').value==='/tmp/unlearning-base/unlearn/ga');
      await frame.click('#validate');
      await frame.waitForSelector('#action-message .check-failed');
      assert((await frame.$eval('#action-message',el=>el.textContent)).includes('/tmp/unlearning-base'));
      await frame.select('#model-source','huggingface');
      await frame.$eval('#model',el=>{el.value='org/browser-test';el.dispatchEvent(new Event('input',{bubbles:true}));});
      assert.equal(await frame.$eval('#action-message',el=>el.textContent),'');
      await frame.click('[data-method="npo"]');
      await frame.click('.advanced-training summary');
      await frame.select('#scheduler', 'cosine');
      await frame.select('#forget-split', 'forget10');
      assert.equal(await value('retain-split'), 'retain90');
      await frame.evaluate(() => {
        for (const [id, value] of Object.entries({'warmup-ratio':0.12,'gradient-accumulation':4,'max-length':256,'lora-rank':8,'lora-alpha':64,'lora-dropout':0.1,'output-root':'outputs/browser-test'})) {
          const el = document.getElementById(id); el.value = value; el.dispatchEvent(new Event('input', {bubbles:true}));
        }
      });
      await frame.click('#validate');
      await frame.waitForFunction(() => document.querySelector('#action-message').textContent.match(/校验通过|Configuration valid/));
      assert((await frame.$eval('#action-message',el=>el.textContent)).includes('/models/org/browser-test'));
      await frame.click('#start');
      await frame.waitForFunction(() => document.querySelector('#run-state').dataset.state === 'running');
      assert.equal(submitted.lang, language);
      assert.equal(submitted.lr_scheduler_type, 'cosine');
      assert.equal(submitted.warmup_ratio, 0.12);
      assert.equal(submitted.gradient_accumulation_steps, 4);
      assert.equal(submitted.max_length, 256);
      assert.equal(submitted.lora_rank, 8);
      assert.equal(submitted.lora_alpha, 64);
      assert.equal(submitted.lora_dropout, 0.1);
      assert.equal(submitted.evaluation, false);
      assert.equal(submitted.device_map,"auto");
      assert.deepEqual(submitted.gpus,[0]);
      assert.equal(submitted.output_auto,false);
      assert.equal(await frame.$eval('#start', el=>el.disabled), true);
      if (embedded) {
        const messages = await page.evaluate(() => messages);
        const params = messages.filter(m=>m.type==='trustllm-hub-params').at(-1).chapter_params;
        const expected = expectedParams(submitted);
        assert.deepEqual(params, expected);
        assert.equal(await page.evaluate(() => JSON.parse(localStorage.getItem('hub.env.unlearning.v1')).env.device), 'auto');
      }
      await frame.click('#stop');
      await frame.waitForFunction(() => document.querySelector('#run-state').dataset.state === 'stopped');
      for (const method of ['ga','simnpo','me','dpo','idk','rmu','npo']) {
        await frame.click(`[data-method="${method}"]`);
        assert.equal(await frame.$eval(`[data-method="${method}"]`, el=>el.getAttribute('aria-pressed')), 'true');
        await frame.evaluate(() => {
          for (const [id, value] of Object.entries({beta:0.27,gamma:0.6,layers:'0,1,2','steering-coeff':2.5,'retain-weight':3.0})) {
            const el=document.getElementById(id); el.value=value; el.dispatchEvent(new Event('input',{bubbles:true}));
          }
        });
        await frame.click('#validate');
        await frame.waitForFunction(()=>document.querySelector('#action-message').textContent.match(/校验通过|Configuration valid/));
        await frame.click('#start');
        await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='running');
        assert.equal(submitted.method, method);
        assert.equal(submitted.retain_loss,method==='rmu'?'activation_mse':'kl');
        assert.equal(await frame.$eval('#retain-loss',el=>el.disabled),false);
        assert.equal(submitted.device, 'auto');
        assert.equal(submitted.evaluation, false);
        if (['npo','simnpo','dpo'].includes(method)) assert.equal(submitted.beta,0.27);
        else assert(!('beta' in submitted));
        if (method==='simnpo') assert.equal(submitted.gamma,0.6);
        else assert(!('gamma' in submitted));
        assert.equal('chosen_path' in submitted, method==='dpo');
        assert.equal('refusal_path' in submitted, method==='idk');
        if (method==='rmu') {
          assert.equal(submitted.update,'native_local');
          assert.equal(submitted.layers,'0,1,2');
          assert.equal(submitted.steering_coeff,2.5);
          assert.equal(submitted.retain_weight,3.0);
          assert(!('lora_rank' in submitted));
          assert.equal(await frame.$eval('#lora-settings',el=>el.hidden && el.disabled),true);
        } else {
          assert.equal(submitted.update,'lora');
          assert.equal(submitted.lora_rank,8);
          assert(!('layers' in submitted));
          assert.equal(submitted.retain_weight,3.0);
        }
        if (embedded) {
          const params = await page.evaluate(()=>messages.filter(m=>m.type==='trustllm-hub-params').at(-1).chapter_params);
          const expected=expectedParams(submitted);
          assert.deepEqual(params,expected);
        }
        await frame.click('#stop');
        await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='stopped');
      }
      // Full updates omit LoRA parameters and survive method switching/reload.
      await frame.click('#lora');
      await frame.click('#validate');
      await frame.waitForFunction(()=>document.querySelector('#action-message').textContent.match(/校验通过|Configuration valid/));
      await frame.click('#start');
      await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='running');
      assert.equal(submitted.lora,false);
      assert.equal(submitted.update,'full');
      assert(!('lora_rank' in submitted));
      await frame.click('#stop');
      await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='stopped');
      await frame.click('[data-method="rmu"]');
      assert.equal(await frame.$eval('#lora',el=>el.disabled&&!el.checked),true);
      await frame.click('[data-method="ga"]');
      assert.equal(await frame.$eval('#lora',el=>!el.disabled&&!el.checked),true);
      await frame.click('#lora');
      await frame.click('[data-method="idk"]');
      await frame.select('#benchmark','muse');
      assert.equal(await frame.$eval('[data-method="npo"]',el=>el.getAttribute('aria-pressed')),'true');
      for(const method of ['dpo','idk'])assert.equal(await frame.$eval(`[data-method="${method}"]`,el=>el.disabled),true);
      assert.equal(await frame.$eval('#forget-split',el=>el.matches(':disabled')),true);
      await frame.select('#muse-corpus','books');
      for(const method of ['ga','npo','simnpo','me','rmu']) {
        await frame.click(`[data-method="${method}"]`);
        await frame.click('#validate');
        await frame.waitForFunction(()=>document.querySelector('#action-message').textContent.match(/校验通过|Configuration valid/));
        await frame.click('#start');
        await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='running');
        assert.equal(submitted.benchmark,'muse');
        assert.equal(submitted.muse_corpus,'books');
        assert.equal(submitted.muse_source,'huggingface');
        assert.equal(submitted.muse_forget_split,'forget');
        assert.equal(submitted.muse_retain_split,'retain1');
        assert(!('forget_split' in submitted));
        assert(!('muse_data_root' in submitted));
        if(embedded) {
          const params=await page.evaluate(()=>messages.filter(m=>m.type==='trustllm-hub-params').at(-1).chapter_params);
          assert.equal(params.benchmark,'muse');assert.equal(params.muse_corpus,'books');
        }
        await frame.click('#stop');
        await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='stopped');
      }
      assert.equal(await frame.$('#muse-source'),null);
      assert.equal(await frame.$('#muse-data-root'),null);
      await frame.select('#muse-retain-split','retain2');
      await frame.click('#validate');
      await frame.waitForFunction(()=>document.querySelector('#action-message').textContent.match(/校验通过|Configuration valid/));
      await frame.select('#benchmark','tofu');
      assert.equal(await value('forget-split'),'forget10');
      assert.equal(await frame.$eval('[data-method="idk"]',el=>el.disabled),false);
      await frame.click('[data-method="npo"]');
      // An inactive invalid field must not block another method's validation.
      await frame.$eval('#beta',el=>{el.value='';el.dispatchEvent(new Event('input',{bubbles:true}));});
      await frame.click('[data-method="ga"]');
      await frame.click('#validate');
      await frame.waitForFunction(()=>document.querySelector('#action-message').textContent.match(/校验通过|Configuration valid/));
      await frame.click('[data-method="rmu"]');
      await frame.select('#model-source', 'local');
      await frame.click('#model-options-toggle');
      assert.equal(await frame.$$('.model-option').then(items=>items.length),2);
      await frame.click('.model-option');
      assert.equal(await value('model'), '/models/tofu');
      assert.equal(await value('output-root'),'outputs/browser-test');
      await frame.click('#reset-output');
      await frame.waitForFunction(()=>document.querySelector('#output-root').value==='/models/tofu/unlearn/rmu');
      await frame.evaluate(()=>{
        resetLogs();
        appendLogs(['[phase] 加载模型','Loading checkpoint: 10%|x|','Loading checkpoint: 50%|xx|']);
        appendLogs(['[phase] 开始训练','[progress/training] 0% | 0/2 步','[progress/training] 50% | 1/2 步']);
        appendLogs(['[progress/training] 100% | 2/2 步','[phase] 保存模型完成']);
        appendLogs(['[phase] 开始训练','训练:  0%|          | 0/7 [00:00<?, ?step/s]', '训练:  14%|█         | 1/7 [00:03<00:18, 3.00s/step]']);
        appendLogs(['训练: 100%|██████████| 7/7 [00:15<00:00, 2.14s/step]']);
      });
      const displayedLogs=await frame.$eval('#logs',el=>el.textContent);
      assert.equal(displayedLogs.split('[progress/training]').length-1,1);
      assert(displayedLogs.includes('100% | 2/2 步'));
      assert(!displayedLogs.includes('10%|x|'));
      assert(displayedLogs.includes('Loading checkpoint: 50%'));
      assert.equal(displayedLogs.split('训练:').length-1,1);
      assert(displayedLogs.includes('7/7 [00:15<00:00'));
      assert(!displayedLogs.includes('1/7'));
      await frame.click('#clear');
      assert.equal(await frame.$eval('#logs',el=>el.textContent),'');
      const positions = await frame.evaluate(() => Object.fromEntries(['.environment-panel','.workbench-columns','.output-field','.control-panel','.log-panel'].map(selector => [selector, document.querySelector(selector).getBoundingClientRect().top])));
      const ys = Object.values(positions);
      assert(ys.every((y,i)=>i===0 || y>ys[i-1]));
      if (!embedded) {
        await page.screenshot({path:process.env.SCREENSHOT_PATH || '/tmp/unlearning-training-desktop.png',fullPage:true});
        await page.setViewport({width:390,height:844});
        assert(await frame.evaluate(()=>document.documentElement.scrollWidth <= innerWidth), 'No horizontal overflow on mobile');
        await page.screenshot({path:'/tmp/unlearning-training-mobile.png',fullPage:true});
      }
      if (!embedded) {
        await page.reload();
        await page.waitForFunction(() => !document.querySelector('#start').disabled);
        assert.equal(await page.$eval('#run-state',element=>element.dataset.state),'stopped');
        assert.equal(await page.$eval('#scheduler', el=>el.value), 'cosine');
        assert.equal(await page.$eval('[data-method="rmu"]',el=>el.getAttribute('aria-pressed')), 'true');
        assert.equal(await page.$eval('#layers',el=>el.value), '0,1,2');
        assert.equal(await page.$eval('[data-retain-loss][aria-pressed="true"]',el=>el.dataset.retainLoss),'activation_mse');
        await page.click('[data-method="ga"]');
        assert.equal(await page.$eval('[data-retain-loss][aria-pressed="true"]',el=>el.dataset.retainLoss),'kl');
        assert.equal(await page.$eval('#model', el=>el.value), '/models/tofu');
        assert.equal(await page.$eval('#device', el=>el.value), 'auto');
      }
      await frame.$eval('#model',element=>{element.value='/models/tofu';element.dispatchEvent(new Event('input',{bubbles:true}));});
      await frame.click('#start');
      await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='running');
      const started = starts;
      await frame.goto(frame.url());
      await frame.waitForFunction(id=>document.querySelector('#logs').textContent.includes(id+' log'),{},state.id);
      assert.equal(await frame.$eval('#run-state',element=>element.dataset.state),'running');
      assert.equal(starts,started);
      state = {...state,status:language==='zh'?'failed':'succeeded',finished_at:Date.now()/1000};
      await frame.evaluate(()=>refresh());
      assert.equal(await frame.$eval('#run-state',element=>element.dataset.state),state.status);
      assert.equal(await frame.$eval('#result-job',element=>element.textContent),state.id);
      const finished = state;
      state = {id:'replacement',status:'running'};
      await frame.evaluate(()=>refresh());
      assert.equal(await frame.$eval('#result-job',element=>element.textContent),finished.id);
      assert.equal(await frame.$eval('#stop',element=>element.disabled),true);
      await frame.goto(frame.url());
      await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='idle');
      assert.equal(await frame.$eval('#logs',element=>element.textContent),'');
      assert.equal(await frame.$eval('#stop',element=>element.disabled),true);
      state = {status:'idle'};
      await frame.$eval('#model',element=>{element.value='/models/tofu';element.dispatchEvent(new Event('input',{bubbles:true}));});
      await frame.click('#start');
      await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='running');
      await frame.click('#stop');
      await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='stopped');
      const resetUrl=new URL(frame.url());
      resetUrl.searchParams.set('reset','1');
      await frame.goto(resetUrl.href);
      await frame.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='idle');
      assert.equal(await frame.$eval('#logs',element=>element.textContent),'');
      assert.equal(await frame.$eval('#run-details',element=>element.hidden),true);
      assert.equal(await frame.$eval('#stop',element=>element.disabled),true);
      assert.equal(starts,started+1);
      assert.deepEqual(errors, []);
      await page.close();
    }
    console.log('PASS: all seven methods, method parameters, training requests, Hub messages, persistence and responsive layout');
  } finally { await browser.close(); }
})().catch(error => {console.error(error);process.exit(1);});
