'use strict';
const data = window.MD_RESULTS;
const {tasks,models,colors} = MDCharts;
const $ = (s)=>document.querySelector(s);
const pathIcons={
  pdf:'M6 3h8l5 5v13H5V3h1M14 3v6h5M9 13h6M9 17h4',
  code:'m7 7-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  out:'M6 18 18 6M6 6h12v12', down:'m6 9 6 6 6-6', arrow:'M3 12h18m-7-7 7 7-7 7',
  quote:'M10 5H4v7h5q0 5-5 6M21 5h-6v7h5q0 5-5 6',
  globe:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 12h20M12 2Q3 12 12 22Q21 12 12 2',
  menu:'M3 6h18M3 12h18M3 18h18',close:'M5 5l14 14M5 19 19 5',
  copy:'M8 8h12v13H8zM4 16V4h12', box:'M3 7l9-5 9 5v10l-9 5-9-5ZM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5',
  book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14',
  file:'M6 3h8l5 5v13H5V3h1M14 3v6h5M9 13h6M9 17h4',
  table:'M3 4h18v16H3zM3 10h18M3 15h18M10 4v16',
  download:'M12 2v14m-5-5 5 5 5-5M3 16v5h18v-5',
  target:'M21 12a9 9 0 1 1-9-9M16 12a4 4 0 1 1-4-4M12 12l9-9M16 8V4l4-3v4h3l-3 3z',
  flask:'M9 3h6M10 3v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8',
  layers:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  terminal:'M3 5h18v14H3zM7 9l3 3-3 3m6 0h4',swap:'M8 20V4l-4 4M16 4v16l4-4',
  cursor:'M3 3l18 7-8 3-3 8Z',
};
function icon(key,size=18){
  return `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${pathIcons[key]}"/></svg>`;
}
const authors = [
 ['Shengtao Zhang','1,6'],['Jiaqian Wang','2'],['Ruiwen Zhou','3'],['Haokai Zhang','4'],
 ['Zimeng Chen','1'],['Junwei Liao','1,5'],['Wenjun Xiong','1'],['Haoting Shi','1'],
 ['Albert Meng','6'],['Bingning Wang','6,*'],['Weinan Zhang','1'],['Jun Wang','7'],
 ['Ying Wen','1,5'],['Muning Wen','1,†']
];
const schools=[
 ['Shanghai Jiao Tong University','上海交通大学'],['Xidian University','西安电子科技大学'],
 ['National University of Singapore','新加坡国立大学'],['Zhejiang University','浙江大学'],
 ['Shanghai Innovation Institute','上海创智学院'],['WeChat, Tencent','腾讯微信'],['University College London','伦敦大学学院']
];
const title='MemDist: Memory-Guided Self-Distillation for Recursive Agentic Post-Training';
const arxivId='2612.44208';
const arxivURL=`https://arxiv.org/abs/${arxivId}`;
const bib=`@misc{zhang2026memdist,
  title  = {{MemDist}: Memory-Guided Self-Distillation for Recursive Agentic Post-Training},
  author = {${authors.map(([name])=>name.split(' ').reverse().join(', ')).join(' and\n            ')}},
  year   = {2026},
  eprint = {${arxivId}},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url    = {${arxivURL}}
}`;
let zh = (new URLSearchParams(location.search).get('lang') || window.MD_LANG)==='zh';
const heroCost={model:'9b',task:'average'};
let task='average', model='9b', order='success', bench='alfworld', size='9b', action='plan';
const t=(en,cn)=> zh?cn:en;
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const wordmark='<span class="wordmark">Mem<span>Dist</span></span>';
const brand=()=>`<a class="brand" href="#overview">${wordmark}</a>`;
function pdf(page,text,cls='textlink'){
  const local=window.MD_PAPER || 'MemDist.pdf';
  const href=page ? `${local}#page=${page}` : (location.protocol==='file:' ? local : arxivURL);
  return `<a class="${cls}" href="${href}" target="_blank" rel="noopener">${text}${icon('out',16)}</a>`;
}
const repo=(name,label,cls='textlink')=>`<a href="${readerRoot.href}${name}" class="${cls}">${label}${icon('out',15)}</a>`;
const heading=(n,tag,h)=>`<div><div class="eyebrow"><span>${n}</span>${tag}</div><h2>${h}</h2></div>`;
const pages=()=>({abstract:t('Abstract','摘要'),method:t('Method','方法'),theory:t('Theory','理论'),results:t('Results','结果'),training:t('Training','训练轨迹'),code:t('Repository','代码'),docs:t('Docs','文档')});
function topbar(){
  return `<a class="skip" href="#content">${t('Skip to content','跳到正文')}</a><div class="wrap bar">
    ${brand()}<nav id="navigation" aria-label="${t('Sections','章节')}">${Object.entries(pages()).map(([id,name])=>`<a href="#${id}">${name}</a>`).join('')}</nav>
    <div class="language">${icon('globe',16)}<button lang="en" data-lang="en" aria-pressed="${!zh}">EN</button><span>/</span><button lang="zh-CN" data-lang="zh" aria-pressed="${zh}">中文</button></div>
    <button id="menu" aria-label="${t('Menu','导航')}" aria-expanded="false" aria-controls="navigation">${icon('menu',23)}</button></div>`;
}
function hero(){
  return `<section id="overview"><div class="wrap hero">
    <div class="hero-content">
      <h1><span class="word">${wordmark}</span><span class="title">${t('Memory-Guided Self-Distillation for<br>Recursive Agentic Post-Training','面向智能体递归后训练的<br>记忆引导自蒸馏')}</span></h1>
      <div class="byline">${authors.map(([name,refs])=>`<span>${name}<sup>${refs}</sup></span>`).join(' ')}</div>
      <button class="aff-link" data-panel="team">${t('Affiliations & contact','作者单位与联系方式')}${icon('down',15)}</button>
      <div class="actions">
        ${pdf(0,icon('pdf',19)+t('Read paper','阅读论文'),'button primary')}
        <a href="${repositoryURL}" class="button" target="_blank" rel="noopener">${icon('code',19)}GitHub</a>
        <button data-panel="cite" class="button minimal">${icon('quote',17)}BibTeX</button>
      </div>
      ${MDCharts.costChart(zh)}
    </div>
    <figure class="radial">
      <div id="flower">${MDCharts.wheel(data,zh)}</div>
      <figcaption>
        <div class="legend">${Object.entries(colors).map(([key,val])=>`<span><i style="background:${val}"></i>${key}${key==='MemDist'?' (1×)':''}</span>`).join('')}</div>
      </figcaption>
    </figure>
  </div>
  <div class="wrap"><div class="stats">${[
      ['10<span> / 12</span>',t('Settings with the highest<br>test success rate','测试成功率居首的设置')],
      ['+7.9–9.9<small> '+t('pp','个百分点')+'</small>',t('Average gain over the<br>strongest baseline','平均成功率领先最强基线')],
      ['50–74<span>%</span>',t('Fewer total GPU-hours<br>than GRPO','较 GRPO 节省的总 GPU 时')],
      ['61–76<span>%</span>',t('Fewer total GPU-hours<br>than SEED','较 SEED 节省的总 GPU 时')]
    ].map(([v,l])=>`<div><strong>${v}</strong><p>${l}</p></div>`).join('')}</div></div></section>`;
}
function method(){
  const description=t('The parent builds memory, the teacher finds improved trajectories, and a student trains on them without the retrieved hints. Only a student that passes validation replaces the parent.','父模型积累记忆，教师借助记忆找出更好的轨迹。学生在移除记忆提示后学习这些轨迹，通过验证才能替换父模型。');
  return `<section class="wrap chapter" id="method"><div class="heading">
    ${heading('01',t('Method','方法'),t('Efficient exploration and memory distillation','高效探索，记忆蒸馏'))}
    ${pdf(5,t('Figure 3 · Paper','论文图 3'))}</div>
    <button class="paper-figure" data-figure="3" id="open-figure" aria-label="${t('Enlarge the method figure','放大方法图')}" aria-haspopup="dialog">
      <img src="assets/method.svg" width="907" height="600" alt="${description}">
    </button></section>`;
}
function zoomFigure(button){
  const dialog=$('#lightbox');
  const image=button.querySelector('img');
  dialog.setAttribute('aria-label',t('Figure ','图 ')+button.dataset.figure);
  dialog.innerHTML=`<div class="zoom-toolbar"><button data-scale="-1" aria-label="${t('Zoom out','缩小')}">−</button>
    <button data-scale="1" aria-label="${t('Zoom in','放大')}">+</button>
    <button id="exit-zoom" aria-label="${t('Close','关闭')}">${icon('close',22)}</button></div>
    <div class="viewport" tabindex="0"></div>`;
  const viewport=dialog.querySelector('.viewport'),figure=image.cloneNode(false);
  viewport.append(figure);
  const controls=[...dialog.querySelectorAll('[data-scale]')];
  const fit=()=>{
    const pointX=(viewport.scrollLeft+viewport.clientWidth/2)/figure.clientWidth;
    const pointY=(viewport.scrollTop+viewport.clientHeight/2)/figure.clientHeight;
    figure.style.width=Math.round(viewport.clientWidth*scale)+'px';
    viewport.scrollLeft=pointX*figure.clientWidth-viewport.clientWidth/2;
    viewport.scrollTop=pointY*figure.clientHeight-viewport.clientHeight/2;
    controls[0].disabled=scale<=1;
    controls[1].disabled=scale>=5;
  };
  let scale=innerWidth<850?Math.min(4,1000/innerWidth):1;
  controls.forEach(btn=>btn.onclick=()=>{scale=Math.max(1,Math.min(5,scale*1.35**Number(btn.dataset.scale)));fit();});
  $('#exit-zoom').onclick=()=>dialog.close();
  dialog.onclick=e=>{if(e.target===dialog)dialog.close();};
  dialog.showModal();fit();
  viewport.scrollTo(0,0);
  window.addEventListener('resize',fit);
  dialog.onclose=()=>window.removeEventListener('resize',fit);
}

function choices(group,items,current,label,cls='choices'){
  return `<div class="${cls}" role="group" aria-label="${label}">${Object.entries(items).map(([k,v])=>`<button data-group="${group}" data-id="${k}" aria-pressed="${k===current}">${v}</button>`).join('')}</div>`;
}
function results(){
  return `<section class="paper-band" id="results"><div class="wrap chapter">
    <div class="heading">${heading('02',t('Results','实验结果'),t('Success and training cost','成功率与训练成本'))}
      <div class="tools"><button class="textlink" id="csv">${icon('download',17)}${t('Data · CSV','下载数据 · CSV')}</button>${pdf(9,t('Table 1','论文表 1'))}</div></div>
    <div class="choose-model"><span>Qwen3.5</span>${choices('model',models,model,t('Backbone','模型'))}</div>
    ${choices('task',{average:t('Average','四项平均'),...tasks},task,t('Benchmark','基准'),'tabs')}
    <div id="benchmark-result" aria-live="polite"></div>
    <details class="smallnote"><summary>${t('How to read the results','结果与计时口径')}</summary><span id="scope"></span> ${t('Test success rate (SR) is the mean of three evaluations of the selected model. Individual benchmarks show ± one sample standard deviation. Cost counts GPU-hours up to the selected checkpoint or memory snapshot.','测试成功率取选定模型三次评测的均值，单项结果同时给出样本标准差。成本统计至选定检查点或记忆快照，单位为 GPU 时。')}</details>
    </div></section>`;
}
const costFmt=v=>v.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1});
let comparator=null;
function updateResults(){
  const previous=new Map([...document.querySelectorAll('.chart-table tbody tr')].map(row=>[row.dataset.key,{
    y:row.getBoundingClientRect().top,bars:[...row.querySelectorAll('.track>div')].map(v=>v.getBoundingClientRect().width)
  }]));
  const avg=task==='average';
  const rows=Object.entries(data[model]).map(([m,v])=>[m,...v[task]]);
  const maxH=Math.max(...rows.map(r=>r[3])), maxSR=Math.max(...rows.map(r=>r[1]));
  const md=rows.find(r=>r[0]==='MemDist');
  const runner=rows.filter(r=>r!==md).sort((a,b)=>b[1]-a[1])[0];
  comparator=comparator||runner[0];
  rows.sort((a,b)=>order==='success'?b[1]-a[1]:a[3]-b[3]);
  const context=avg?t('Across all four benchmarks','四项平均'):tasks[task];
  const info=avg?t('Simple mean success rate and total cost.','成功率取四项算术平均，成本为四项合计。'):({
    alfworld:t('134 held-out household tasks.','134 道未见过的家庭场景测试题。'),
    webshop:t('109 shopping tasks. Success requires an exact match.','109 道购物测试题，商品与要求完全匹配才算成功。'),
    scienceworld:t('200 test tasks. Success requires 100 points.','200 道测试题，获得满分 100 分才算成功。'),
    automationbench:t('100 test tasks. Success requires full rubric credit.','100 道测试题，评分规则要求获得满分才算成功。')
  })[task];
  $('#scope').textContent=info;
  const names={success:avg?t('Mean Test SR','平均测试成功率'):t('Test SR ± std','测试成功率 ± 标准差'),cost:avg?t('Total GPU-hours','总 GPU 时'):t('GPU-hours','GPU 时')};
  const bar=(share,c)=>`<div aria-hidden="true" class="track"><div style="width:${share*100}%;background:${c}"></div></div>`;
  $('#benchmark-result').innerHTML=`<div class="comparison">
    <label>${wordmark} <span>vs</span> <select id="comparator" aria-label="${t('Comparison method','对比方法')}">${Object.keys(data[model]).filter(k=>k!=='MemDist'&&k!=='Base').map(k=>`<option ${k===comparator?'selected':''}>${k}</option>`).join('')}</select></label>
    <div><span>${t('Test SR','测试成功率')}</span><b id="sr-diff"></b></div>
    <div><span>${t('GPU-hours','GPU 时')}</span><b id="cost-diff"></b></div></div>
    <table class="chart-table" aria-label="${context} · Qwen3.5-${models[model]}">
    <thead><tr><th scope="col">${t('Method','方法')}</th>${Object.keys(names).map(key=>`<th scope="col" aria-sort="${order===key?(key==='success'?'descending':'ascending'):'none'}"><button data-sort="${key}" title="${t('Sort by ','排序依据 ')+names[key]}">${names[key]} ${key==='success'?'↑':'↓'}</button></th>`).join('')}</tr></thead>
    <tbody>${rows.map(([name,sr,std,cost])=>{
      const color=colors[name]||'#adbbc4';
      return `<tr data-key="${name}" class="${name==='MemDist'?'ours':''}">
        <th scope="row">${name==='ReST-EM'?'ReST<sup>EM</sup>':name}</th>
        <td><div class="metric">${bar(sr/100,color)}<span class="${sr===maxSR?'leader':''}">${sr.toFixed(2)}%${avg?'':` <small>± ${std.toFixed(2)}</small>`}</span></div></td>
        <td><div class="metric">${bar(cost/maxH,color)}<span>${costFmt(cost)}</span></div></td></tr>`;
    }).join('')}</tbody></table>`;
  function compare(){
    comparator=$('#comparator').value;
    const [ref,,cost]=data[model][comparator][task];
    const gap=md[1]-ref,change=(md[3]/cost-1)*100;
    for(const [id,val,fmt,higher] of [['#sr-diff',gap,gap.toFixed(2)+t(' pp',' 个百分点'),true],['#cost-diff',change,change.toFixed(1)+'%',false]]){
      const el=$(id);
      el.textContent=(val>0?'+':'')+fmt.replace('-','−');
      el.className=val===0?'':(val>0)===higher?'better':'worse';
      if(!reduceMotion.matches) el.animate([{opacity:.15,transform:'translateY(6px)'},{opacity:1,transform:'none'}],{duration:310,easing:'ease-out'});
    }
    for(const row of document.querySelectorAll('.chart-table tbody tr'))row.classList.toggle('reference',row.dataset.key===comparator);
  }
  $('#comparator').onchange=compare;
  compare();
  animateTable(previous);

}
function exportCSV(){
  const rows=[['backbone','method','benchmark','test_sr_pct','test_std_pp','gpu_hours','cost_type']];
  for (const [m,methods] of Object.entries(data))
    for (const [name,entries] of Object.entries(methods))
      for (const [key,[mean,std,hours]] of Object.entries(entries))
        rows.push(['Qwen3.5-'+models[m],name,tasks[key]||'Average',mean.toFixed(2),std==null?'':std.toFixed(2),hours.toFixed(1),key==='average'?'sum':'selected']);
  const blob=new Blob([rows.map(r=>r.join(',')).join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download='MemDist-Table1-Test-SR-and-Cost.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1500);
}

const campaignPaths={alfworld:'memrl_campaign.py#L547',webshop:'memrl_campaign.py#L547',scienceworld:'scienceworld/campaign.py#L51',automationbench:'automationbench/campaign.py#L54'};
const moduleLink=(path,label)=>`<a href="${readerRoot.href}python/memdist/${path}" title="${path.split('#')[0]}"><span>${label}</span></a>`;
function repository(){
  return `<section class="wrap chapter" id="code">
    <div class="heading">${heading('03',t('Repository','代码仓库'),t('From command to training loop','从启动命令到训练循环'))}
    ${repo('README.md',icon('book',16)+' README · v0.2.0')}</div>
    <div class="flow">
      <div class="flow-start">${moduleLink('cli.py#L326','memdist run')}
        ${icon('arrow',24)}${moduleLink('recipes.py#L38','recipes.py')}
        ${icon('arrow',24)}${moduleLink('config.py#L436','config.py')}</div>
      <div class="branch"></div>
      <div class="bench-links">${Object.entries(tasks).map(([k,v])=>moduleLink('benchmarks/'+campaignPaths[k],v)).join('')}</div>
      <div class="branch merge"></div>
      <div class="flow-core">${moduleLink('core/campaign.py#L87','run_outer()')}</div>
      <div class="flow-end">
         ${moduleLink('core/workflow.py#L112',t('Discovery','记忆发现'))}
         ${icon('arrow',19)}${moduleLink('core/paired_advantage.py#L148',t('Selection','轨迹筛选'))}
         ${icon('arrow',19)}${moduleLink('sft/h20_trainer.py#L180',t('Distillation','选择性蒸馏'))}
      </div>
    </div>
    <div class="run">
      <div class="run-config">
       <h3>${t('Run a paper configuration','复现论文实验')}</h3>
       <div class="picker"><label>${t('Benchmark','任务基准')}<select id="benchmark">${Object.entries(tasks).map(([k,n])=>`<option value="${k}" ${bench===k?'selected':''}>${n}</option>`).join('')}</select></label>
       <label>${t('Backbone','模型')}<select id="size">${Object.entries(models).map(([k,n])=>`<option value="${k}" ${size===k?'selected':''}>${n}</option>`).join('')}</select></label></div>
       <div id="recipe"></div>
      </div>
      <div class="shell">
        <div>${choices('action',{plan:t('Plan','预览'),check:t('Check','检查'),run:t('Run','训练')},action,t('Command','命令'),'commands')}
          <button id="copy">${icon('copy',15)}${t('Copy','复制')}</button>
        </div>
        <pre tabindex="0"><code id="cmd"></code></pre>
      </div>
    </div>
  </section>`;
}
function updateCommand(){
  const ab=bench==='automationbench',sw=bench==='scienceworld';
  const settings=`--benchmark ${bench} --size ${size}`;
  let lines=[];
  if(action==='plan'){
    lines=['python3.12 -m venv .venv-dev','source .venv-dev/bin/activate',`python -m pip install -e '.[dev]'`,'',`memdist plan ${settings}`];
  }else{
    lines=['source .venv-rollout/bin/activate'];
    if(!ab&&!sw) lines.push('export SEED=42','export MEMDIST_ARCHIVE_ROOT="$PWD/records"');
    const location=ab?'$AUTOMATIONBENCH_RUN_ROOT':`$PWD/runs/${bench}-${size}-01`;
    const args=`${settings} \\\n  --sft-python "$PWD/.venv-sft/bin/python" \\\n  --output-dir "${location}"`;
    lines.push('',`memdist ${action} ${args}`);
  }
  $('#cmd').textContent=lines.join('\n');
  const path=`configs/${bench}/qwen35-${size==='moe'?'35b-a3b':size}.yaml`;
  $('#recipe').innerHTML=repo(path,icon('file',15)+t('Profile','配置')+' · '+(sw?'FP32':'BF16'))+
    guideLink(ab||sw?bench:'environment',t('Setup guide','环境配置指南'));
}

function popup(kind){
  const dialog=$('#info');
  const isCite=kind==='cite';
  if(dialog.contains($('#notice')))document.body.append($('#notice'));
  dialog.innerHTML=`<div><button aria-label="${t('Close','关闭')}" class="dismiss">${icon('close',22)}</button>
    <h3 id="info-title">${isCite?t('Cite MemDist','引用 MemDist'):t('Affiliations & contact','作者单位与联系方式')}</h3>
    ${isCite?`<pre>${esc(bib)}</pre><button class="button primary" id="bib-copy">${icon('copy')}${t('Copy BibTeX','复制 BibTeX')}</button>`:
      `<ol>${schools.map(([en,cn])=>`<li>${t(en,cn)}</li>`).join('')}</ol><p>* ${t('Project leader at WeChat, Tencent','腾讯微信项目负责人')} · Bingning Wang</p>
        <p>† ${t('Corresponding author','通讯作者')} · Muning Wen<br><a href="mailto:muningwen@sjtu.edu.cn">muningwen@sjtu.edu.cn</a></p>`}</div>`;
  dialog.setAttribute('aria-labelledby','info-title');
  dialog.querySelector('.dismiss').onclick=()=>dialog.close();
  if(isCite)$('#bib-copy').onclick=()=>copy(bib);
  dialog.onclick=e=>{if(e.target===dialog)dialog.close();};
  dialog.showModal();
}
let timer;
async function copy(text){
  let done=false;
  try{await navigator.clipboard.writeText(text);done=true;}catch{
    const temp=document.createElement('textarea');
    temp.value=text;
    temp.style.cssText='position:fixed;top:0;opacity:0';
    (document.querySelector('dialog[open]')||document.body).append(temp);
    temp.select();try{done=document.execCommand('copy');}catch{}temp.remove();
  }
  const notice=$('#notice');
  (document.querySelector('dialog[open]')||document.body).append(notice);
  notice.textContent=done?t('Copied','已复制'):t('Select the text and copy it manually.','请选中文字复制。');
  clearTimeout(timer);timer=setTimeout(()=>{notice.textContent='';document.body.append(notice);},1850);
}
function activePage(){
  let name='overview';
  for(const id of Object.keys(pages())) if($('#'+id).getBoundingClientRect().top<130) name=id;
  if(scrollY+innerHeight>=document.documentElement.scrollHeight-3)name='docs';
  return name;
}
function setActive(){
  const name=activePage();
  for(const a of document.querySelectorAll('#navigation a')) {
    if(a.hash==='#'+name)a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  }
}
let traffic;
function showTraffic(){
  if(!traffic)return;
  const el=$('#traffic');
  const fmt=new Intl.NumberFormat(zh?'zh-CN':'en-US');
  el.querySelector('.views').textContent=fmt.format(traffic.page_pv);
  el.querySelector('.visitors').textContent=fmt.format(traffic.page_uv);
  el.hidden=false;
}
async function recordPageView(){
  const homepage='https://ssttzhang.github.io/MemDist/';
  if(![homepage,homepage+'index.html'].includes(location.origin+location.pathname))return;
  try{
    const response=await fetch('https://bsz.iirose.cn/api',{
      method:'POST',headers:{'x-bsz-referer':homepage},
      credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(8000)
    });
    if(!response.ok)return;
    const {success,data}=await response.json();
    if(!success || ![data?.page_pv,data?.page_uv].every(n=>Number.isSafeInteger(n)&&n>=0))return;
    traffic=data;
    showTraffic();
  }catch{
    // Keep the footer usable when the counter is blocked or unavailable.
  }
}
function render(){
  document.documentElement.lang=zh?'zh-CN':'en';
  document.title=t(title,'MemDist · 面向智能体递归后训练的记忆引导自蒸馏');
  $('#mast').innerHTML=topbar();
  stopTraining();
  $('#content').innerHTML=hero()+abstractSection()+method()+theory()+results()+trainingSection()+repository()+documentation();
  $('#end').innerHTML=`<div class="wrap foot">${brand()}<span>${t('Code · Apache 2.0','代码 · Apache 2.0')}</span>
    <div id="traffic" hidden title="${t('Page views and estimated unique visitors via Busuanzi','不蒜子统计的累计浏览量与估算独立访客数')}">
      <span>${t('Views','浏览量')} <b class="views"></b></span> · <span>${t('Visitors','访客数')} <b class="visitors"></b></span>
    </div>
    ${pdf(0,t('Paper','论文'))}<button data-panel="cite">BibTeX</button>
    <a href="#overview">${t('Back to top','回到顶部')} ↑</a></div>`;
  showTraffic();
  MDCharts.bindOverview($('#overview'),data,zh,heroCost);
  updateResults();
  bindTheory();
  bindGuides();
  bindTraining();
  updateCommand();
  $('#info').onclose=()=>document.body.append($('#notice'));
  $('#csv').onclick=exportCSV;
  $('#copy').onclick=()=>copy($('#cmd').textContent);
  $('#benchmark').onchange=e=>{bench=e.target.value;updateCommand();};
  $('#size').onchange=e=>{size=e.target.value;updateCommand();};
  for (const button of document.querySelectorAll('[data-figure]')) button.onclick=()=>zoomFigure(button);
  $('#menu').onclick=()=>$('#menu').setAttribute('aria-expanded',$('#mast').classList.toggle('expanded'));
  setActive();
}
function closeMenu(){
  $('#mast').classList.remove('expanded');$('#menu').setAttribute('aria-expanded','false');
}
document.addEventListener('click',e=>{
  if(!e.target.closest('#menu'))closeMenu();
  const el=e.target.closest('button');
  if(!el)return;
  const d=el.dataset;
  if(d.lang && (d.lang==='zh')!==zh){
    const section=activePage();
    // Translated paragraphs wrap differently. Keep the current handbook subsection in view.
    const linkedHeading=section==='docs' ? document.getElementById('guide-'+activeGuide.split('/')[2]) : null;
    const nearest=section==='docs' && [...document.querySelectorAll('#guide :is(h3,h4,h5)')]
      .filter(h=>h.getBoundingClientRect().top<innerHeight*.55).pop();
    const linkedTop=linkedHeading?.getBoundingClientRect().top;
    const keepLink=linkedTop>=0 && linkedTop<innerHeight*1.1;
    const anchor=keepLink?linkedHeading.id:nearest?.id||section;
    const offset=keepLink?Math.min(linkedTop,innerHeight*.4):document.getElementById(anchor).getBoundingClientRect().top;
    zh=!zh;
    const loc=new URL(location.href);
    loc.searchParams.set('lang',d.lang);
    try{history.replaceState(null,'',loc);}catch{}
    render();
    document.dispatchEvent(new Event('languagechange'));
    // Allow the translated figures and surrounding text to finish layout first.
    requestAnimationFrame(()=>{
      const point=(document.getElementById(anchor)||$('#'+section)).getBoundingClientRect().top;
      scrollTo({top:scrollY+point-offset,behavior:'instant'});
    });
  }
  if(d.panel)popup(d.panel);
  if(d.group){
    el.parentElement.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b===el));
    if(d.group==='model')model=d.id;
    if(d.group==='task')task=d.id;
    if(d.group==='action'){action=d.id;updateCommand();}
    else if(d.group==='gap')showScenario(d.id);
    else if(d.group==='runmodel'){trainingModel=d.id;bindTraining(true);}
    else {comparator=null;updateResults();}
  }
  if(d.sort){
    order=d.sort;updateResults();
    $('[data-sort="'+order+'"]').focus({preventScroll:true});
  }
});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMenu();});
window.addEventListener('scroll',setActive,{passive:true});
render();
// Language changes call render() again, but only a new document counts as a view.
recordPageView();
if(isGuideHash())requestAnimationFrame(()=>navigateGuide());
else if(location.hash)requestAnimationFrame(()=>document.getElementById(location.hash.slice(1))?.scrollIntoView());

