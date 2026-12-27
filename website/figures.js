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
  function bindWheel(container,data,zh) {
    const all=[...container.querySelectorAll('.sector')],hub=container.querySelector('#hub');
    let saved=null;
    function draw(active){
      for(const s of all){
        s.classList.toggle('selected',s===active);
        s.setAttribute('aria-pressed',s===saved?'true':'false');
      }
      container.classList.toggle('is-reading',Boolean(active));
      if(!active){hub.innerHTML=center(zh);return;}
      const {model,task}=active.dataset;
      hub.innerHTML=Object.entries(colors).map(([m,color],i)=>{
        const y=291+i*29;
        return `<circle cx="274" cy="${y}" r="6" fill="${color}"/>
          <text x="334" y="${y}" dy=".35em" class="hub-score">${data[model][m][task][0].toFixed(2)}%</text>`;
      }).join('');
    }
    for (const s of all) {
      s.onpointerenter=e=>{if(e.pointerType==='mouse') draw(s);};
      s.onpointerleave=()=>draw(saved);
      s.onfocus=()=>draw(s);
      s.onblur=()=>draw(saved);
      s.onclick=()=>{saved=saved===s?null:s;draw(saved);};
      s.onkeydown=e=>{
        if(e.key==='Enter'||e.key===' '){e.preventDefault();s.onclick();}
        if(e.key==='Escape'){saved=null;draw(null);}
        if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
          e.preventDefault();
          all[(all.indexOf(s)+(e.key==='ArrowRight'?1:11))%12].focus();
        }
      };
    }
  }
  return {wheel,bindWheel,colors,models,tasks};
})();
