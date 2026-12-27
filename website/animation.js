// Motion only interpolates the reveal, never the measured rewards or counts.
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
let tableObserver;
function animateTable(previous){
  tableObserver?.disconnect();
  if(reduceMotion.matches)return;
  const table=$('.chart-table');
  const move=()=>{
    for(const [i,row] of [...table.tBodies[0].rows].entries()){
      const before=previous.get(row.dataset.key);
      const offset=before?before.y-row.getBoundingClientRect().top:0;
      if(Math.abs(offset)>2 && Math.abs(offset)<table.offsetHeight){
        row.animate([{transform:`translateY(${offset}px)`},{transform:'none'}],{duration:430,easing:'cubic-bezier(.2,.8,.35,1)'});
      }
      [...row.querySelectorAll('.track>div')].forEach((bar,j)=>{
        const width=bar.getBoundingClientRect().width;
        if(!width)return;
        bar.animate([{width:(before?.bars[j]||0)+'px'},{width:width+'px'}],
          {duration:before?440:660,delay:before?0:i*34,fill:'backwards',easing:'cubic-bezier(.18,.8,.28,1)'});
      });
    }
  };
  if(!previous.size && 'IntersectionObserver' in window){
    tableObserver=new IntersectionObserver(([entry],obs)=>{
      if(entry.isIntersecting){obs.disconnect();move();}
    },{threshold:.12});
    tableObserver.observe(table);
  }else move();
}

let trainingModel='9b', replayFrame, replayObserver, timelineState, seenMotion=false;
function stopTraining(){
  cancelAnimationFrame(replayFrame);
  replayObserver?.disconnect();
}
const playbackIcons={
  play:'<path d="M6 3v18l15-9z"/>',
  pause:'<path d="M5 4h5v16H5zm9 0h5v16h-5z"/>',
  again:'<path d="M5 9a8 8 0 1 1 .25 7M5 3v6h6" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
};
function trainingSection(){
  return `<section class="wrap chapter" id="training">
    <div class="heading"><h2>${t('Teacher and student trajectories','教师与学生的训练轨迹')}</h2>${pdf(12,t('Figure 5','论文图 5'))}</div>
    <p class="observation">${t('In <strong>30 of 38 accepted updates</strong>, the memory-free student achieved a higher validation success rate than its memory-assisted teacher. Across all 38, the mean margin was <strong>5.6 percentage points</strong>.','在 <strong>38 次获接受的更新</strong>中，无记忆学生有 <strong>30 次</strong>在验证集上的成功率高于同轮记忆增强教师。按全部 38 次更新计算，学生平均高出 <strong>5.6 个百分点</strong>。')}</p>
    <div id="motion">
      <div class="playbar">
        ${choices('runmodel',models,trainingModel,t('Training backbone','训练模型'))}
        <div class="transport"><button id="play" type="button"></button>
          <input type="range" min="0" step="1" value="0" id="scrub" aria-label="${t('Outer iteration','外层迭代轮次')}">
          <output for="scrub" id="clock"></output>
        </div>
      </div>
      <div class="plot-head">
        <strong>${t('Valid SR gain over the initial model (pp)','相对初始模型的验证成功率增益（百分点）')}</strong>
        <div class="series"><span><i class="teacher-line"></i>${t('Teacher','教师')}</span>
          <span><i class="student-line"></i>${t('Student','学生')}</span>
          <span><i class="hollow"></i>${t('Not accepted','未通过验证')}</span>
          <span><i class="carried"></i>${t('Model retained','沿用上一模型')}</span></div>
      </div>
      <div id="panels"></div>
      <div class="x-axis">${t('Outer iteration','外层迭代轮次')}</div>
    </div>
  </section>`;
}
function trajectoryPanel(key,points){
  const n=points.length-1;
  const max=key==='automationbench'?16:80,step=max/4;
  const X=i=>42+450*i/n, Y=v=>189-169*v/max;
  const trace=(a,b,style)=>`<path class="${style}" d="M${X(a.round)} ${Y(a.v)}L${X(b.round)} ${Y(b.v)}"/>`;
  const ticks=Array.from({length:5},(_,i)=>`<path class="gridline" d="M42 ${Y(i*step)}h450"/><text class="y-tick" x="31" y="${Y(i*step)}" dy=".35em">${i*step}</text>`).join('');
  const bottom=points.map(p=>`<text class="x-tick" x="${X(p.round)}" y="216">${p.round}</text>`).join('');
  const area=points.map(p=>`${X(p.round)},${Y(p.retained)}`).join(' ');
  let lines='',markers='';
  for(const p of points.slice(1)){
    const a=points[p.round-1];
    if(a.round)lines+=trace({...a,v:a.teacher},{...p,v:p.teacher},'teacher-path');
    lines+=trace({...a,v:a.retained},{...p,v:p.retained},'student-path'+(p.accepted?'':' retained'));
    for(const isTeacher of [true,false]){
      const value=isTeacher?p.teacher:p.student;
      if(value===null) continue;
      const sd=isTeacher?p.teacherSd:p.studentSd;
      const passed=isTeacher?p.teacherQualified:p.accepted;
      const x=X(p.round),y=Y(value);
      const label=isTeacher?t('Teacher','教师'):t('Student','学生');
      const tooltip=`${tasks[key]} · ${models[trainingModel]} · ${t('Round','轮次')} ${p.round} · ${label}  ${value.toFixed(2)} ± ${sd.toFixed(2)} pp`;
      const low=Y(value-sd),high=Y(value+sd);
      markers+=`<g class="measure ${isTeacher?'memory':'sft'} ${passed?'passed':'not-passed'}"><title>${tooltip}</title>
        <path class="uncertainty" d="M${x} ${low}V${high} M${x-3} ${low}h6 M${x-3} ${high}h6"/>
        ${isTeacher?`<circle cx="${x}" cy="${y}" r="4.3"/>`:`<rect x="${x-4}" y="${y-4}" width="8" height="8"/>`}</g>`;
    }
  }
  return `<figure class="panel" data-task="${key}">
    <figcaption>${tasks[key]}<span class="current-gain"></span></figcaption>
    <svg viewBox="0 0 512 227" role="img" aria-label="${tasks[key]} · ${models[trainingModel]} · ${t('Validation gain in percentage points','验证成功率增益，单位为百分点')}">
      <defs><clipPath id="show-${key}"><rect width="43" height="227"/></clipPath></defs>
      ${ticks}${bottom}<g clip-path="url(#show-${key})">
        <polygon class="gain-area" points="${area} ${X(n)},189"/>
        ${lines}${markers}</g><circle cx="42" cy="189" r="4" class="base-point"/>
    </svg>
    <table class="sr-only"><caption>${tasks[key]} · ${models[trainingModel]}</caption>
      <thead><tr><th>${t('Round','轮次')}</th><th>${t('Teacher','教师')}</th><th>${t('Student','学生')}</th><th>${t('Retained','沿用模型')}</th></tr></thead>
      <tbody>${points.slice(1).map(p=>`<tr><th>${p.round}</th><td>${p.teacher.toFixed(2)}</td><td>${p.student?.toFixed(2)??'—'}</td><td>${p.retained.toFixed(2)}</td></tr>`).join('')}</tbody>
    </table>
  </figure>`;
}

function bindTraining(switched=false){
  stopTraining();
  const dataset=window.MD_TRAJECTORIES[trainingModel];
  const total=Math.max(...Object.values(dataset).map(series=>series.length-1));
  const play=$('#play'),slide=$('#scrub'),clock=$('#clock');
  $('#panels').innerHTML=Object.keys(tasks).map(k=>trajectoryPanel(k,dataset[k])).join('');
  const views=[...document.querySelectorAll('#panels .panel')].map(panel=>({
    clip:panel.querySelector('clipPath rect'),label:panel.querySelector('.current-gain'),series:dataset[panel.dataset.task]
  }));
  const initial=switched || timelineState===undefined;
  let position=initial ? total : Math.min(timelineState,total);
  let running=false,started=0,pausedAt=0;
  const ms=880;
  slide.max=total;
  function show(at){
    position=timelineState=Math.min(total,Math.max(0,at));
    const whole=Math.floor(position);
    slide.value=whole;
    clock.textContent=t(`Round ${whole} / ${total}`,`第 ${whole} / ${total} 轮`);
    for(const {clip,label,series} of views){
      const end=series.length-1,p=series[Math.min(whole,end)];
      const x=Math.min(position,end);
      clip.setAttribute('width', 42+450*x/end+6);
      const retained='+'+p.retained.toFixed(1);
      if(label.textContent!==retained)label.textContent=retained;
    }
  }
  function state(){
    const iconName=running?'pause':position>=total?'again':'play';
    const label=running?t('Pause','暂停'):position>=total?t('Replay','重播'):t('Play','播放');
    play.setAttribute('aria-label',label);play.title=label;
    play.innerHTML=`<svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">${playbackIcons[iconName]}</svg>`;
  }
  function pause(){
    cancelAnimationFrame(replayFrame);running=false;state();
  }
  function frame(time){
    if(!running)return;
    show(pausedAt+Math.max(0,time-started)/ms);
    if(position>=total){pause();return;}
    replayFrame=requestAnimationFrame(frame);
  }
  function start(){
    seenMotion=true;
    if(position>=total)show(0);
    pausedAt=position;
    started=performance.now();running=true;state();
    replayFrame=requestAnimationFrame(frame);
  }
  function manual(){seenMotion=true;firstView=false;resume=false;}
  play.onclick=()=>{manual();if(running)pause();else start();};
  slide.oninput=()=>{manual();show(Number(slide.value));pause();};
  let firstView=(switched || !seenMotion) && !reduceMotion.matches,resume=false;
  show(position);state();
  if('IntersectionObserver' in window){
    replayObserver=new IntersectionObserver(([e])=>{
      if(e.isIntersecting && e.intersectionRatio>=.14){
        if(firstView||resume){firstView=false;resume=false;start();}
      }else if(!e.isIntersecting && running){resume=true;pause();}
    },{threshold:[0,.14]});
    replayObserver.observe($('#motion'));
  }
}

