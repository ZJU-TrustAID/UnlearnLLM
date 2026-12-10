'use strict';
renderLangToggle('language-switch');
const standaloneHeader=document.getElementById('standalone-header');
standaloneHeader.hidden=embedded();
document.getElementById('standalone-reset').addEventListener('click',()=>{
  if(!confirm(t('app.reset.confirm')))return;
  const url=new URL(location.href);url.searchParams.set('reset','1');location.assign(url.href);
});
window.addEventListener('load',()=>{
  const url=new URL(location.href);
  if(url.searchParams.get('reset')==='1'){url.searchParams.delete('reset');history.replaceState(null,'',url.href);}
});
// Keep the selected language when a guide or source link opens another page.
for (const link of document.querySelectorAll('a[href]')) {
  const href = link.getAttribute('href');
  if (href.startsWith('#')) continue;
  const url = new URL(href, location.href);
  if (url.origin !== location.origin) continue;
  url.searchParams.set('lang', lang());
  link.href = url.href;
}
