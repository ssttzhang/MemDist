// Handbook routes share the same section IDs in both languages and in the offline copy.
const guideGroups=[
  ['Overview','项目概览',[
    ['algorithm','Training algorithm','训练算法'],
    ['paper-recipes','Paper profiles','论文配置与结果'],
    ['repository-layout','Source map','源码结构']]],
  ['Reproduction','实验复现',[
    ['environment','GPU setup','环境安装'],
    ['reproduction','Running experiments','复现实验'],
    ['configuration','YAML profiles','配置文件'],
    ['validation','Tests and builds','测试与打包']]],
  ['Task guides','专项指南',[
    ['scienceworld','ScienceWorld','ScienceWorld'],
    ['automationbench','AutomationBench','AutomationBench']]]
];
const guideList=guideGroups.flatMap(group=>group[2]);
const guidePath=id=>id==='configuration'?'configs/README.md':'docs/'+id+'.md';
// Bundled files open locally. A copied link or a new tab opens the same file on GitHub.
const repositoryURL='https://github.com/ssttzhang/MemDist';
const readerRoot=new URL(repositoryURL+'/blob/main/');
const hasFileBase=['http:','https:','file:'].includes(location.protocol);
const isGuideHash=(route=location.hash)=>route.startsWith('#docs/');
let activeGuide=isGuideHash()?location.hash:'#docs/algorithm';
const currentGuide=()=>guideList.find(([id])=>id===activeGuide.split('/')[1])?.[0]||'algorithm';
const guideLink=(id,label)=>`<a class="textlink" href="#docs/${id}">${label}${icon('arrow',16)}</a>`;
const guideRoute=(key,hash='')=>{
  const guide=guideList.find(([id])=>guidePath(id)===key);
  return guide?'#docs/'+guide[0]+(hash?'/'+hash.slice(1):''):null;
};
const guideHTML=id=>(zh?window.MD_ZH:window.MD_DOCS)[guidePath(id)];

function documentation(){
  return `<section id="docs" class="wrap chapter">
    <div class="heading">${heading('04',t('Documentation','文档'),t('Project handbook','项目手册'))}
      <div class="guide-lookup">
        <svg aria-hidden="true" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.8" viewBox="0 0 24 24"><circle cx="10" cy="10" r="7"/><path d="M15 15l6 6"/></svg>
        <input id="find-guide" type="search" placeholder="${t('Search the handbook','搜索手册')}" aria-label="${t('Search the handbook','搜索手册')}" autocomplete="off" aria-controls="matches">
        <div id="matches" hidden></div>
      </div>
    </div>
    <div class="guide-layout">
      <aside>
      <nav class="guide-nav" aria-label="${t('Chapters','文档章节')}">
        ${guideGroups.map(([en,cn,items])=>`<div><b>${t(en,cn)}</b>${items.map(([id,name,label])=>`<a data-chapter="${id}" href="#docs/${id}">${t(name,label)}</a>`).join('')}</div>`).join('')}
      </nav>
      <select id="mobile-chapter" aria-label="${t('Chapter','文档章节')}">${guideGroups.map(([en,cn,items])=>`<optgroup label="${t(en,cn)}">${items.map(([id,name,label])=>`<option value="${id}">${t(name,label)}</option>`).join('')}</optgroup>`).join('')}</select>
      </aside>
      <article id="guide" tabindex="-1"></article>
    </div>
  </section>`;
}

// On small screens move the shared benchmark and precision out of each row.
function groupProfiles(table){
  const columns=[t('Size','模型'),t('Hints','记忆上限'),t('Floor','最低分'),t('Test SR %','Test SR %')];
  for(const [i,cell] of [1,3,4,5].map(i=>table.tHead.rows[0].cells[i]).entries()){
    const caption=document.createElement('span');
    caption.className='wide-caption';
    caption.textContent=cell.textContent;
    const compact=document.createElement('span');
    compact.className='narrow-caption';
    compact.title=cell.textContent;
    compact.textContent=columns[i];
    cell.replaceChildren(caption,compact);
  }
  const original=table.tBodies[0];
  let previous='';
  for(const row of [...original.rows]){
    const shared=row.cells[0].textContent+' · SFT '+row.cells[2].textContent;
    if(shared!==previous){
      const group=table.createTBody();
      const title=group.insertRow();
      title.className='profile-heading';
      const name=document.createElement('th');
      name.colSpan=4;
      name.scope='rowgroup';
      name.textContent=shared;
      title.append(name);
      previous=shared;
    }
    table.tBodies[table.tBodies.length-1].append(row);
  }
  original.remove();
}

function renderGuide(id){
  const el=$('#guide');
  el.dataset.chapter=id;
  $('#mobile-chapter').value=id;
  for (const link of document.querySelectorAll('.guide-nav a')) {
    if(link.dataset.chapter===id)link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
  // Only MarkdownIt-rendered, bundled content. Resolve references from the original file.
  el.innerHTML=guideHTML(id);
  const root=readerRoot;
  const base=new URL(guidePath(id),root);
  for(const a of el.querySelectorAll('a[href]')){
    const dest=new URL(a.getAttribute('href'),base);
    if(dest.protocol===root.protocol && dest.host===root.host && dest.pathname.startsWith(root.pathname)){
      const path=decodeURIComponent(dest.pathname.slice(root.pathname.length));
      a.href=guideRoute(path,dest.hash)||dest.href;
    }else{
      a.target='_blank';
      a.rel='noopener';
    }
  }
  for(const a of el.querySelectorAll('a:not([href])'))a.replaceWith(...a.childNodes);
  const headings=Array.from(el.querySelectorAll('h1,h2,h3'));
  const contents=[];
  for(const old of headings){
    const heading=document.createElement('h'+(Number(old.tagName.slice(1))+2));
    heading.innerHTML=old.innerHTML;
    heading.id='guide-'+old.id;
    heading.tabIndex=-1;
    old.replaceWith(heading);
    if(old===headings[0])continue;
    const url='#docs/'+id+'/'+old.id;
    contents.push(`<option value="${url}">${esc(old.textContent)}</option>`);
    heading.innerHTML=`<a href="${url}">${heading.innerHTML}</a>`;
  }
  const top=el.querySelector('h3');
  const header=document.createElement('div');
  header.className='guide-title';
  el.prepend(header);
  header.append(top);
  if(contents.length){
    const toc=document.createElement('select');
    toc.setAttribute('aria-label',t('On this page','本页目录'));
    toc.innerHTML=`<option value="">${t('On this page','本页目录')}</option>`+contents.join('');
    toc.onchange=()=>{
      if(!toc.value)return;
      openGuide(toc.value);
      toc.selectedIndex=0;
    };
    header.append(toc);
  }
  for(const pre of el.querySelectorAll('pre')){
    const box=document.createElement('div');
    box.className='guide-sample';
    const copyButton=document.createElement('button');
    copyButton.innerHTML=icon('copy',16)+t('Copy','复制');
    copyButton.onclick=()=>copy(pre.textContent.trimEnd());
    const lang=pre.firstElementChild.className.replace('language-','')||t('Code','代码');
    box.innerHTML=`<div><span>${esc(lang)}</span></div>`;
    box.firstChild.append(copyButton);
    pre.replaceWith(box);
    box.append(pre);
    pre.tabIndex=0;
  }
  if(id==='paper-recipes')groupProfiles(el.querySelector('table'));
  for(const table of el.querySelectorAll('table')){
    const box=document.createElement('div');
    box.className='guide-table';
    table.replaceWith(box);
    box.append(table);
    box.tabIndex=0;
  }
  const n=guideList.findIndex(row=>row[0]===id);
  const next=guideList[n+1],prev=guideList[n-1];
  el.insertAdjacentHTML('beforeend',`<nav class="guide-pager" aria-label="${t('More chapters','相邻章节')}">
    ${prev?`<a href="#docs/${prev[0]}">← ${t(prev[1],prev[2])}</a>`:''}
    ${next?`<a href="#docs/${next[0]}">${t(next[1],next[2])} →</a>`:''}
    </nav>`);
}

// Render on activation even when a preview suppresses URL changes.
function openGuide(route){
  if(!isGuideHash(route))return;
  navigateGuide(route);
  if(hasFileBase && location.hash!==route){
    try{history.pushState(null,'',route);}catch{/* Read-only preview. */}
  }
}
function navigateGuide(route=location.hash){
  if(!isGuideHash(route))return;
  activeGuide=route;
  if($('#guide').dataset.chapter!==currentGuide())renderGuide(currentGuide());
  $('#matches').hidden=true;
  $('#find-guide').value='';
  const target=document.getElementById('guide-'+route.split('/')[2])||$('#guide');
  target.focus({preventScroll:true});
  (target.id==='guide'?$('#docs'):target).scrollIntoView({behavior:'instant'});
}

function searchHandbook(query){
  const results=$('#matches');
  results.hidden=!query.trim();
  if(results.hidden)return;
  const needle=query.trim().toLowerCase();
  const found=[];
  for(const [id,name,label] of guideList){
    const article=document.createElement('div');
    article.innerHTML=guideHTML(id);
    let section;
    for(const element of article.children){
      if(element.matches('h1,h2,h3')){
        const main=element.matches('h1');
        section={url:'#docs/'+id+(main?'':'/'+element.id),chapter:t(name,label),title:element.textContent,main,seen:false};
      }
      if(!section.seen && (element.textContent.toLowerCase().includes(needle) ||
          (section.main && section.chapter.toLowerCase().includes(needle)))){
        found.push(section);
        section.seen=true;
      }
    }
  }
  results.innerHTML=found.map(item=>`<a href="${item.url}">${item.main?'':`<b>${item.chapter}</b>`}${esc(item.title)}</a>`).join('')||
    `<span>${t('No sections found','没有找到相关章节')}</span>`;
}

function bindGuides(){
  renderGuide(currentGuide());
  const input=$('#find-guide');
  input.oninput=()=>searchHandbook(input.value);
  input.onfocus=()=>searchHandbook(input.value);
  $('#mobile-chapter').onchange=e=>openGuide('#docs/'+e.target.value);
  $('.guide-lookup').onkeydown=e=>{
    if(e.key==='Escape'){$('#matches').hidden=true;input.blur();return;}
    const matches=Array.from(document.querySelectorAll('#matches:not([hidden]) a'));
    if(!matches.length)return;
    if(e.target===input&&e.key==='Enter'&&!e.isComposing)matches[0].click();
    if(e.key==='ArrowDown'||e.key==='ArrowUp'){
      e.preventDefault();
      const next=matches.indexOf(e.target)+(e.key==='ArrowDown'?1:-1);
      (matches[next]||input).focus();
    }
  };
  $('.guide-lookup').onfocusout=e=>{
    if(!e.currentTarget.contains(e.relatedTarget))$('#matches').hidden=true;
  };
}
window.addEventListener('hashchange',()=>{
  if(isGuideHash())navigateGuide();
  else if(location.hash==='#docs' || !location.hash){
    activeGuide='#docs/algorithm';
    if($('#guide').dataset.chapter!=='algorithm')renderGuide('algorithm');
  }
});
document.addEventListener('click',event=>{
  if(event.button!==0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey)return;
  const link=event.target.closest('a[href^="#"]');
  if(!link)return;
  const route=link.getAttribute('href');
  if(isGuideHash(route)){
    event.preventDefault();
    openGuide(route);
  }else if(!hasFileBase || route==='#docs'){
    const section=document.getElementById(route.slice(1));
    if(!section)return;
    event.preventDefault();
    section.scrollIntoView();
    if(hasFileBase && location.hash!==route){
      try{history.pushState(null,'',route);}catch{/* Read-only preview. */}
    }
  }
},true);
