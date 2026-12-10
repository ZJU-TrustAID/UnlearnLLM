const puppeteer=require('puppeteer'),assert=require('node:assert/strict');
const base=process.env.UNLEARNING_TEST_URL||'http://127.0.0.1:18793';
(async()=>{const browser=await puppeteer.launch({executablePath:process.env.CHROMIUM_PATH,headless:true,args:['--no-sandbox']});try{
for(const language of ['zh','en']){
 const page=await browser.newPage();await page.setViewport({width:1440,height:1000});const errors=[];let state={status:'idle'},posts=0,submitted;
 page.on('pageerror',e=>errors.push(e.message));await page.setRequestInterception(true);
 page.on('request',req=>{
  const route=new URL(req.url()).pathname;const reply=body=>req.respond({contentType:'application/json',body:JSON.stringify(body)});
  if(route==='/api/train/status')return reply(state);
  if(route==='/api/train/logs')return reply({job_id:state.id,lines:[],next_offset:0});
  if(route==='/api/train/start'){posts++;submitted=JSON.parse(req.postData());state={id:'one-job',status:'running',output_dir:'/tmp/example',started_at:Date.now()/1000};return reply(state);}
  if(route==='/api/train/stop'){state={...state,status:'stopped',return_code:-15};return reply(state);}
  if(route==='/api/gpus')return reply([{index:4,name:'Test GPU',memory_free_mb:20000}]);
  if(route==='/api/models/local')return reply([]);return req.continue();
 });
 await page.goto(base+'/?reset=1&lang='+language);await page.waitForFunction(()=>!document.querySelector('#start').disabled);
 assert.equal(await page.$eval('#standalone-header',e=>getComputedStyle(e).display),'flex');assert(await page.$('#lang-toggle'));
 await page.$eval('#model',e=>{e.value='/tmp/test-base';e.dispatchEvent(new Event('input',{bubbles:true}));});
 await page.click('[data-fill-example="rmu"]');assert.equal(await page.$eval('[data-retain-loss][aria-pressed="true"]',e=>e.dataset.retainLoss),'activation_mse');
 await page.click('[data-retain-loss="none"]');assert.equal(await page.$eval('#retain-weight',e=>e.disabled),true);
 await page.reload();await page.waitForFunction(()=>!document.querySelector('#start').disabled);
 assert.equal(await page.$eval('[data-retain-loss][aria-pressed="true"]',e=>e.dataset.retainLoss),'none');
 await page.click('[data-retain-loss="activation_mse"]');assert.equal(await page.$eval('#retain-weight',e=>e.disabled),false);
 await page.click('[data-retain-loss="none"]');await page.click('#start');await page.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='running');
 assert.equal(submitted.retain_loss,'none');assert.equal(submitted.update,'native_local');assert.equal(posts,1);
 assert.equal(await page.$eval('#standalone-reset',e=>e.disabled),true);
 await page.reload();await page.waitForFunction(()=>document.querySelector('#run-state').dataset.state==='running');assert.equal(posts,1);
 await page.click('#stop');await page.waitForFunction(()=>!document.querySelector('#standalone-reset').disabled);
 await page.screenshot({path:'/tmp/unlearning-standalone-'+language+'.png'});
 await page.setViewport({width:390,height:844});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.setViewport({width:1440,height:1000});
 page.once('dialog',d=>d.accept());await Promise.all([page.waitForNavigation(),page.click('#standalone-reset')]);
 await page.waitForFunction(()=>document.querySelector('[data-method="npo"]').getAttribute('aria-pressed')==='true');
 assert.equal(await page.$eval('[data-retain-loss][aria-pressed="true"]',e=>e.dataset.retainLoss),'ce');assert.equal(await page.$eval('#model',e=>e.value),'');assert.equal(posts,1);assert.deepEqual(errors,[]);
 console.log('PASS standalone '+language+': reset, RMU none/restore, persisted form, task reconnect without re-submit, mobile');await page.close();
}
}finally{await browser.close();}})().catch(e=>{console.error(e);process.exit(1)});
