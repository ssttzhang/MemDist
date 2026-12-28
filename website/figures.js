/* Figure 1. Distances from the inner circle encode Test SR / MemDist Test SR
   within a benchmark and backbone. Labels give the absolute means. */
const MDCharts = (() => {
  const colors = {MemDist:'#d35832', GRPO:'#476e95', SEED:'#368778'};
  const models = {'9b':'9B',moe:'35B-A3B','27b':'27B'};
  const tasks = {alfworld:'ALFWorld',webshop:'WebShop',scienceworld:'ScienceWorld',automationbench:'AutomationBench'};
  function polar(r,a) {
    const t = a * Math.PI / 180;
    return [320 + r*Math.sin(t),320 - r*Math.cos(t)].map(n=>n.toFixed(3)).join(',');
  }
  function arc(r,a,b) {
    return `M${polar(r,a)} A${r} ${r} 0 0 ${a<b?1:0} ${polar(r,b)}`;
  }
  function slice(lo,hi,a,b) {
    return `${arc(hi,a,b)} L${polar(lo,b)} A${lo} ${lo} 0 0 0 ${polar(lo,a)} Z`;
  }
  function roundText(id,text,r,a,b,kind) {
    const lower = (a+b)/2 > 90 && (a+b)/2 < 270;
    return `<path id="${id}" d="${lower?arc(r+5,b,a):arc(r-5,a,b)}" fill="none"/>
      <text class="${kind}" text-anchor="middle"><textPath href="#${id}" startOffset="50%">${text}</textPath></text>`;
  }
  const center = zh=>`<text x="320" y="316" class="hub-name"><tspan fill="#161719">Mem</tspan><tspan fill="#d04e24">Dist</tspan></text>
    <text x="320" y="346" class="hub-label">${zh?'成功率 (%)':'Test SR (%)'}</text>`;
  function wheel(data,zh) {
    const R=83, L=148;
    let out=`<svg class="wheel" viewBox="0 0 640 640" role="group" aria-label="${zh?'各模型测试成功率，选择扇区查看对比':'Test success rates. Select a sector to compare methods.'}">
      <circle cx="320" cy="320" r="278" fill="#fcfbf7" stroke="#deded6"/>`;
    for (const r of [R,R+L*.25,R+L*.5,R+L*.75,R+L,245])
      out+=`<circle cx="320" cy="320" r="${r}" fill="none" stroke="${r===R+L?'#cc8e74':'#d8dbd5'}" stroke-width="${r===R+L?1.5:1}" stroke-dasharray="${r===245?'none':'3 3'}"/>`;
    Object.entries(tasks).forEach(([task,title],i)=>{
      const a=90*i;
      out+=roundText('task'+i,title,301,a,a+90,'arc-task');
      out+=`<path d="${arc(279,a+1,a+89)}" stroke="#889599" fill="none" stroke-width="1.7"/>
        <path d="M${polar(82,a)} L${polar(287,a)}" stroke="#b6bfb9"/>
        <circle cx="${polar(287,a).split(',')[0]}" cy="${polar(287,a).split(',')[1]}" r="2.5" fill="#61747a"/>`;
      Object.entries(models).forEach(([model,name],j)=>{
        const base=a+30*j, values=data[model], ref=values.MemDist[task][0];
        const scores=Object.keys(colors).map(m=>m+' '+values[m][task][0].toFixed(2)+'%').join(', ');
        out+=`<g class="sector" role="button" aria-pressed="false" data-model="${model}" data-task="${task}" tabindex="0" aria-label="${title} ${name}, ${scores}">
          <path class="fan-bg" d="${slice(82,277,base+.3,base+29.7)}" fill="transparent"/>
          ${roundText('size'+i+j,name,261,base,base+30,'arc-model')}`;
        Object.entries(colors).forEach(([key,color],k)=>{
          const v=values[key][task][0], r=R+L*v/ref, mid=base+5.9+k*9.1;
          const left=mid-4.06, right=mid+4.06, flip=mid>180;
          out+=`<path d="${slice(R,r,left,right)}" fill="${color}"/>`;
          if(key==='MemDist') out+=`<text transform="translate(${polar(r-12,mid)}) rotate(${mid-90+(flip?180:0)})" text-anchor="${flip?'start':'end'}" dy=".35em" class="bar-value">${v.toFixed(1)}</text>`;
        });
        out+='</g>';
      });
    });
    return out+`<circle cx="320" cy="320" r="81" fill="#fffefa" stroke="#cdd2cc"/>
      <g id="hub" text-anchor="middle" aria-hidden="true">${center(zh)}</g></svg>`;
  }

  function costChart(zh) {
    return `<figure class="compute" aria-label="${zh?'训练成本对比':'Training cost comparison'}">
      <figcaption><div class="compute-heading">
        <strong>GPU-hours <svg width="15" height="18" viewBox="0 0 15 18" aria-hidden="true"><path d="M7.5 1v15m-6-6 6 6 6-6" stroke="currentColor" stroke-width="1.7" fill="none"/></svg></strong>
        <label><select id="cost-task" aria-label="${zh?'基准':'Benchmark'}">
          ${Object.entries({average:zh?'四项合计':'4-benchmark total', ...tasks}).map(([id,name])=>
            `<option value="${id}">${name}</option>`).join('')}
        </select><svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.7"/></svg></label>
      </div>
      <div class="compute-model" role="group" aria-label="${zh?'模型':'Backbone'}">
        ${Object.entries(models).map(([id,name])=>`<button data-cost-model="${id}">${name}</button>`).join('')}
      </div></figcaption>
      <div class="cost-plot" aria-live="polite" aria-atomic="true">
        ${Object.entries(colors).map(([name,color])=>`
          <div style="--method:${color}" data-method="${name}">
            <div class="cost-key">${name} <b></b></div>
            <strong></strong>
            <div class="meter" aria-hidden="true"><i></i></div>
          </div>`).join('')}
      </div>
    </figure>`;
  }

  // Use Table 1's total directly. Adding rounded per-benchmark cells can differ.
  function updateCost(plot,data,model,task,zh) {
    const values=data[model];
    const ref=values.MemDist[task][2];
    const max=Math.max(...Object.keys(colors).map(m=>values[m][task][2]));
    for(const item of plot.children){
      const name=item.dataset.method, cost=values[name][task][2];
      item.querySelector('strong').textContent=cost.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1});
      item.querySelector('b').textContent=(name==='MemDist'?'1':(cost/ref).toFixed(2))+'×';
      item.querySelector('i').style.width=100*cost/max+'%';
      if(name!=='MemDist'){
        const delta=Math.abs(100*(1-ref/cost)).toFixed(1)+'%';
        item.title=zh?`与 ${name} 相比，MemDist 的 GPU 时${ref<cost?'减少':'增加'} ${delta}`:
          `MemDist uses ${delta} ${ref<cost?'fewer':'more'} GPU-hours than ${name}.`;
      }
    }
  }

  function bindOverview(root,data,zh,selection) {
    const container=root.querySelector('#flower'), plot=root.querySelector('.cost-plot');
    const menu=root.querySelector('#cost-task'), buttons=root.querySelectorAll('[data-cost-model]');
    const all=[...container.querySelectorAll('.sector')],hub=container.querySelector('#hub');
    // Hover and focus preview a setting. Only an explicit selection persists.
    const selectedSector=()=>all.find(s=>s.dataset.model===selection.model&&s.dataset.task===selection.task);
    let saved=selectedSector();
    function choose(task,model) {
      selection.task=task;
      selection.model=model;
      saved=selectedSector();
      draw(saved);
    }
    menu.onchange=()=>choose(menu.value,selection.model);
    for(const b of buttons)b.onclick=()=>choose(selection.task,b.dataset.costModel);

    function draw(active){
      for(const s of all){
        s.classList.toggle('selected',s===active);
        s.setAttribute('aria-pressed',s===saved?'true':'false');
      }
      container.classList.toggle('is-reading',Boolean(active));
      const view=active?active.dataset:selection;
      menu.value=view.task;
      for(const b of buttons)b.setAttribute('aria-pressed',b.dataset.costModel===view.model);
      updateCost(plot,data,view.model,view.task,zh);
      if(!active){hub.innerHTML=center(zh);return;}
      const {model,task}=active.dataset;
      hub.innerHTML=Object.entries(colors).map(([m,color],i)=>{
        const y=291+i*29;
        return `<circle cx="274" cy="${y}" r="6" fill="${color}"/>
          <text x="334" y="${y}" dy=".35em" class="hub-score">${data[model][m][task][0].toFixed(2)}%</text>`;
      }).join('');
    }
    draw(saved);
    for (const s of all) {
      s.onpointerenter=e=>{if(e.pointerType==='mouse') draw(s);};
      s.onpointerleave=()=>draw(saved);
      s.onfocus=()=>draw(s);
      s.onblur=()=>draw(saved);
      s.onclick=()=>choose(saved===s?'average':s.dataset.task,s.dataset.model);
      s.onkeydown=e=>{
        if(e.key==='Enter'||e.key===' '){e.preventDefault();s.onclick();}
        if(e.key==='Escape')choose('average',selection.model);
        if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
          e.preventDefault();
          all[(all.indexOf(s)+(e.key==='ArrowRight'?1:11))%12].focus();
        }
      };
    }
  }
  return {wheel,costChart,bindOverview,colors,models,tasks};
})();
