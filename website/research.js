// Abstract from the accompanying manuscript, with paragraph breaks for the web.
function abstractSection(){
  const copy=zh?[
    '如何让智能体在与环境的交互中持续改进，仍是一项核心挑战。现有研究主要沿两条路线展开。免训练的递归自我改进方法通过复用外部记忆提升表现，但提升空间受限于冻结模型的能力。智能体后训练通常通过拒绝采样微调或在线强化学习更新模型参数，但探索过程仍然缺乏引导，在线更新也成本高昂且常常不稳定。',
    '两条路线的交汇点是递归式智能体后训练。它用经验引导探索，并迭代更新模型参数。然而，现有方法往往依赖外部专家，对轨迹不加区分地进行蒸馏，训练成本也很高。',
    '为此，我们提出 <strong>MemDist</strong>，一种由记忆引导的自蒸馏框架，让智能体自主、高效地将自身经验有选择地内化到模型参数中。每轮迭代分三步。在发现阶段，父模型固定参数，积累记忆，再借助检索到的记忆充当自己的教师。在筛选阶段，我们只保留优势轨迹，即教师在同一任务上优于父模型的轨迹。在蒸馏阶段，我们移除轨迹中的检索记忆，通过离线监督微调训练无记忆学生。学生只有通过验证后才会替换父模型。',
    '理论上，我们证明筛选更有利于高回报的有效教师轨迹，并给出无记忆学生在蒸馏后超越记忆增强教师的条件。在 Qwen3.5 的 9B、27B 和 35B-A3B 三个模型上，MemDist 在 ALFWorld、WebShop、ScienceWorld 和 AutomationBench 四个基准上的平均测试成功率比各自最强的基线高 7.9 至 9.9 个百分点。四个基准合计，MemDist 比 GRPO 少用 50% 至 74% 的 GPU 时，比 SEED 少用 61% 至 76%，且 27B 的总节省幅度高于 9B。'
  ]:[
    'Enabling agents to improve continuously through environmental interaction remains a central challenge. Existing efforts largely follow two paradigms. Training-free <em>recursive self-improvement</em> methods reuse external memory to improve performance, but remain bounded by the capabilities of the frozen model. Instead, <em>agentic post-training</em> updates model weights, typically through rejection-sampling fine-tuning or online reinforcement learning, yet its exploration remains unguided, and online updates are costly and often unstable.',
    'At the intersection of these two paradigms, <em>recursive agentic post-training</em> combines experience-guided exploration with iterative weight updates, but existing methods often rely on external experts, distill trajectories indiscriminately, and incur heavy training costs.',
    'To address these limitations, we propose <strong>MemDist</strong>, a <strong>Mem</strong>ory-guided Self-<strong>Dist</strong>illation framework that internalizes the agent’s own experience into its weights autonomously, selectively, and efficiently. Specifically, each MemDist iteration has three steps. In <em>Discovery</em>, the frozen parent model accumulates a memory bank and then serves as a memory-assisted teacher with retrieved memories. In <em>Selection</em>, we only retain <em>advantage trajectories</em>, i.e., teacher trajectories on tasks where the teacher outperforms the parent. In <em>Distillation</em>, retrieved memories are removed from these trajectories, and a memory-free student is trained on them via offline supervised fine-tuning and replaces the parent only if it passes validation.',
    'Theoretically, we show that the selection step favors higher returns among valid teacher trajectories and clarify when a memory-free student can surpass its memory-assisted teacher in the distillation step. MemDist consistently outperforms the strongest baseline by 7.9–9.9 percentage points in average test success rate on ALFWorld, WebShop, ScienceWorld, and AutomationBench with three Qwen3.5 models (9B, 27B, and 35B-A3B). Across the four benchmarks, it uses 50–74% fewer total GPU-hours than GRPO and 61–76% fewer than SEED, with larger aggregate savings at 27B than at 9B.'
  ];
  return `<section id="abstract" class="wrap chapter">
    <div class="heading"><h2>${t('Abstract','摘要')}</h2>${pdf(1,t('Abstract · p. 1','论文第 1 页'))}</div>
    <div class="abstract-text">${copy.map(s=>`<p>${s}</p>`).join('')}</div>
    <div class="heading landscape-title"><h3>${t('Research landscape and method comparison','研究版图与方法对比')}</h3>${pdf(2,t('Figure 2','论文图 2'))}</div>
    <button class="paper-figure" data-figure="2" aria-label="${t('Enlarge Figure 2','放大图 2')}" aria-haspopup="dialog">
      <img src="assets/landscape.svg" width="778" height="250" alt="${t('Recursive agentic post-training combines memory-guided exploration with weight updates. Figure 2 compares twelve methods on six dimensions.','递归式智能体后训练结合经验引导的探索和模型参数更新。图中从六个维度比较了十二种方法。')}">
    </button></section>`;
}

// Selection probabilities from the one-task example in Appendix A.2.3.
const scores=[0, .5, 1], parentMass=[.60,.35,.05], teacherMass=[.45,.30,.25];
const qualifies=(g,b)=>g>b && g>=.5;
const meanScore=mass=>mass.reduce((sum,p,i)=>sum+p*scores[i],0);
const teacherMean=meanScore(teacherMass), parentMean=meanScore(parentMass);
function targetFor(k){
  // Eq. (8). At fixed b, sum the chances of reaching each draw before the first hit.
  const weights=scores.map(()=>0);
  scores.forEach((b,j)=>{
    const hit=teacherMass.reduce((sum,p,i)=>sum+(qualifies(scores[i],b)?p:0),0);
    const visits=hit ? (1-(1-hit)**k)/hit : k;
    scores.forEach((g,i)=>{if(qualifies(g,b))weights[i]+=parentMass[j]*visits;});
  });
  const selected=teacherMass.map((p,i)=>p*weights[i]);
  const covered=selected.reduce((a,b)=>a+b);
  const dist=selected.map(p=>p/covered);
  const mean=meanScore(dist);
  return {dist,weights,mean,covered};
}
let attempts=10, scenario='small';
const fixed=x=>x.toFixed(4);
const percent=x=>(x*100).toFixed(2)+'%';
const openedSteps=new Set();
const netSymbol='<i>Δ</i><sub>k</sub><sup>net</sup>';
const gapSymbol='<i>Λ</i><sub>k</sub>(<i>θ</i>)';
function theory(){
  return `<section id="theory" class="wrap chapter">
    <div class="heading"><h2>${t('From selected trajectories to student gains','从轨迹筛选到学生增益')}</h2>
      ${pdf(6,t('Sections 3.3–3.4','论文第 3.3–3.4 节'))}</div>
    <div class="theory-example">${selectionScene()}${gainScene()}</div>
    ${theoryMap()}
  </section>`;
}
function selectionScene(){
  const massBar=(p,cls)=>`<div class="prob-bar ${cls}"><div><i style="width:${100*p}%"></i></div><b>${percent(p)}</b></div>`;
  return `<div class="selection-scene">
    <div class="story-head">
      ${pdf(6,t('Proposition 3.1 · Return reweighting','命题 3.1 · 按回报重新加权'))}
      <label class="budget"><span>${t('Attempt limit','尝试上限')} <i>K</i></span>
        <input id="attempts" type="range" min="1" max="10" step="1" value="${attempts}">
        <output for="attempts">${attempts}</output></label>
    </div>
    <h3>${t('Why does selection favor higher returns?','为什么高回报轨迹更容易入选？')}</h3>
    <p class="story-copy">${t('The parent tries once without memory. The teacher gets up to <i>K</i> tries on the same task. We keep the first valid trajectory that beats the parent and meets the return floor, set to 0.5 in this example.','父模型先独立尝试一次。记忆教师在同一任务上最多尝试 <i>K</i> 次，只保留第一条有效、超过父模型得分且达到回报下限的轨迹。本例下限为 0.5。')}</p>
    <table class="tilt" aria-label="${t('Return distribution before and after first-improvement selection. A check means this return qualifies.','首条改进筛选前后的回报分布。对勾表示达到筛选条件。')}">
      <thead><tr><th scope="col">${t('Return','回报')}</th>
        <th scope="col">${t('Teacher','教师分布')}</th>
        <th scope="col" class="qualifies">${t('Beats parent score','超过的父模型得分')}<span>${scores.map(g=>`<b>${g}</b>`).join('')}</span></th>
        <th scope="col">${t('Selected','入选分布')}</th></tr></thead>
      <tbody>${scores.map((g,i)=>`<tr>
        <th scope="row">${g}</th><td>${massBar(teacherMass[i],'before')}</td>
        <td class="qualifies"><span>${scores.map(b=>`<b aria-label="${b} ${qualifies(g,b)?t('qualifies','达标'):t('excluded','不达标')}" class="${qualifies(g,b)?'hit':'miss'}">${qualifies(g,b)?'✓':'–'}</b>`).join('')}</span></td>
        <td>${massBar(0,'after')}</td></tr>`).join('')}</tbody>
    </table>
    <div class="tilt-total">
      <div>${t('Chance of keeping a sample','该任务入选概率')} <strong id="coverage"></strong></div>
      <div>${t('Mean return','平均回报')} <strong class="before">${fixed(teacherMean)}</strong>
      ${icon('arrow',21)}<strong class="after" id="mean-2"></strong>
      <strong id="selection-gain" class="after"></strong></div>
    </div>
    <p class="story-copy">${t('A higher return can beat more of the parent’s possible scores. Here, only a perfect score beats a half. More tries help the teacher clear this higher bar, so perfect scores account for a larger share of the selected data.','半分只能赢过零分，满分还能赢过半分。尝试次数增加后，教师更有机会在父模型已得半分的题上拿到满分，因此训练数据中满分轨迹的占比上升。')}</p>
    <details class="calculation" id="weights">
      <summary>${t('How the weights are calculated','这些概率是怎么算的？')}</summary>
      <div class="weight-detail">
        <div><p>${t('All attempts are valid here. The parent scores 0, 0.5 and 1 with probabilities 60%, 35% and 5%. Each independent teacher draw beats a zero with probability 0.55 and a half with probability 0.25. A perfect parent score cannot be improved.','本例所有尝试都有效。父模型得 0、0.5、1 分的概率分别为 60%、35%、5%。教师每次独立采样，超过零分的概率为 0.55，超过半分的概率为 0.25。父模型已得满分时没有改进空间。')}</p>
        <p>${t('For each parent score, count the expected number of draws up to the first hit or the limit. For a teacher return <i>g</i>, average those counts over the parent scores it beats, weighted by their probabilities. This gives the weight <i>ω</i> for that return.','对每个父模型得分，计算首次达标或用完预算之前的平均尝试次数（含达标当次）。对教师回报 <i>g</i>，只看它能超过的父模型得分。将各档的平均尝试次数乘以该档出现的概率，再相加，就得到权重 <i>ω</i>。')}</p></div>
        <div><p>${t('Multiply each teacher probability by its weight. The sum of the three products is the chance of keeping a sample, <i>a</i><sub>K</sub>(<i>x</i>). Divide each product by that sum to get the selected distribution.','教师分布的各项概率乘以对应权重，三项乘积之和就是该任务的入选概率 <i>a</i><sub>K</sub>(<i>x</i>)。每项乘积除以这个概率，就得到入选分布。')}</p>
        <div class="math-line"><i>q̄</i><sub>K</sub>(<i>τ̄</i> | <i>x</i>) = <i>P̄</i><sub>T</sub>(<i>τ̄</i> | <i>x</i>) <i>ω</i><sub>K,x</sub>(<i>g</i>) / <i>a</i><sub>K</sub>(<i>x</i>)</div>
        <div id="weight-rows"></div>${pdf(20,t('Worked example · A.2.3','论文算例 · A.2.3'))}</div>
      </div>
    </details>
  </div>`;
}

// These three cases vary only the hypothetical transfer gap.
function gainScene(){
  const stages=[
    ['base',t('Parent','父模型'),'<i>π</i><sub>B</sub>'],
    ['mentor',t('Memory teacher','记忆教师'),'<i>π</i><sub>T</sub>'],
    ['target',t('Selected target','筛选目标'),'<i>P</i><sub>k</sub><sup>⋆</sup>'],
    ['learner',t('Memory-free student','无记忆学生'),'<i>π</i><sub>θ</sub>']
  ];
  const changes=[
    ['recall',t('Memory gain','记忆增益'),t('Discovery','记忆发现')],
    ['select',t('Net selection gain','净筛选增益'),t('Selection','轨迹筛选')],
    ['transfer-loss',t('Transfer gap','迁移差距'),t('Distillation','离线蒸馏')]
  ];
  return `<div class="gain-story">
    <div class="story-head">
      ${pdf(7,t('Theorem 3.2 · Return decomposition','定理 3.2 · 回报分解'))}
      <div class="scenario"><span>${t('Transfer gap','迁移差距')}</span>${choices('gap',{small:t('Small','较小'),equal:t('Break-even','临界'),large:t('Large','较大')},scenario,t('Transfer gap','迁移差距'))}</div>
    </div>
    <h3>${t('How much of that gain can the student keep?','学生能保留多少筛选增益？')}</h3>
    <p class="story-copy" id="case-notes"></p>
    <div class="return-axis">
      <span>${t('Expected return','期望回报')}</span>
      <label class="budget"><span>${t('Attempt limit','尝试上限')} <i>K</i></span>
        <input id="replay-budget" type="range" min="1" max="10" step="1" value="${attempts}">
        <output for="replay-budget" id="active-budget"></output></label></div>
    <div class="waterfall" role="img">
      <div class="flow-plot">
        <div class="teacher-level"></div>
        ${stages.map(([key,label,policy],i)=>`<div class="tower ${key}" style="--offset:${i*28}%">
          <div class="shelf"><span></span></div>
          <b>${label} <em>${policy}</em></b></div>`).join('')}
        ${changes.map(([name,,label],i)=>`<div class="jump ${name}" style="--offset:${16+i*28}%">
          <i></i><span>${label}</span></div>`).join('')}
      </div>
    </div>
    <div class="gain-equation">
      <strong>${t('Student gain','学生增益')}<em></em></strong>${changes.map(([cls,label],j)=>`<span>${['=','+','−'][j]}</span><b class="${cls}"><span>${label}${j===0?'':' <span class="gain-term">'+(j===1?netSymbol:gapSymbol)+'</span>'}</span><em></em></b>`).join('')}
    </div>
    <div id="condition" aria-live="polite"></div>
  </div>`;
}

function showScenario(key){
  scenario=key;
  const {mean}=targetFor(attempts);
  const delta=mean-teacherMean;
  const student={small:mean-.20,equal:teacherMean,large:mean-.50}[key];
  const gap=mean-student;
  const graph=$('.waterfall');
  graph.dataset.case=key;
  const levels=[parentMean,teacherMean,mean,student];
  ['base','teacher','target','student'].forEach((variable,i)=>{
    graph.style.setProperty('--'+variable,levels[i]*100+'%');
    graph.querySelectorAll('.shelf span')[i].textContent=fixed(levels[i]);
  });
  graph.setAttribute('aria-label',[t('Parent','父模型'),t('Teacher','教师'),t('Selected target','筛选目标'),t('Student','学生')].map((name,i)=>name+' '+fixed(levels[i])).join(', '));
  $('#active-budget').textContent=attempts;
  const components=[student-parentMean,teacherMean-parentMean,delta,gap];
  document.querySelectorAll('.gain-equation em').forEach((el,i)=>el.textContent=fixed(components[i]));
  $('#case-notes').textContent=t(
    'In this hypothetical case, the gap between the selected target and the student’s own return is '+fixed(gap)+'. The parent, teacher and selected data are unchanged.',
    '此处假设学生独立执行时的期望回报比筛选目标低 '+fixed(gap)+'。父模型、记忆教师和入选数据保持不变。'
  );
  const relation=student>teacherMean?'>':student===teacherMean?'=':'&lt;';
  const message=student>teacherMean?t('Student leads by','学生领先教师')
    :student===teacherMean?t('Student matches teacher','学生与教师持平'):t('Student trails by','学生落后教师');
  $('#condition').innerHTML=`<span class="ineq"><span class="select">${netSymbol}</span> ${relation} <span class="transfer-loss">${gapSymbol}</span></span>
    <strong>${message} <span>${student===teacherMean?'':fixed(Math.abs(student-teacherMean))}</span></strong>`;
}
function bindTheory(){
  const refresh=(event)=>{
    if(event)attempts=Number(event.target.value);
    $('#attempts').value=attempts;
    $('#replay-budget').value=attempts;
    const target=targetFor(attempts);
    document.querySelectorAll('.prob-bar.after').forEach((bar,i)=>{
      bar.querySelector('i').style.width=(100*target.dist[i])+'%';
      bar.querySelector('b').textContent=percent(target.dist[i]);
    });
    $('.budget output').textContent=attempts;
    $('#coverage').textContent=percent(target.covered);
    $('#mean-2').textContent=fixed(target.mean);
    $('#selection-gain').textContent='+'+fixed(target.mean-teacherMean);
    $('#weight-rows').innerHTML=scores.map((g,i)=>`<div><b>${g}</b><span>${teacherMass[i].toFixed(2)} × ${fixed(target.weights[i])} / ${fixed(target.covered)} ≈ <strong>${percent(target.dist[i])}</strong></span></div>`).join('');
    showScenario(scenario);
  };
  $('#attempts').oninput=refresh;
  $('#replay-budget').oninput=refresh;
  const parts=[...document.querySelectorAll('.theory-map details')];
  const allOpen=()=>parts.every(item=>item.open);
  const updateMap=()=>$('#toggle-map').textContent=allOpen()?t('Collapse all','全部收起'):t('Expand all','全部展开');
  $('#toggle-map').onclick=()=>{
    const next=!allOpen();
    parts.forEach(item=>item.open=next);
    updateMap();
  };
  for(const item of document.querySelectorAll('#theory details')){
    item.open=openedSteps.has(item.id);
    item.ontoggle=()=>{
      if(item.open)openedSteps.add(item.id);
      else openedSteps.delete(item.id);
      updateMap();
    };
  }
  updateMap();
  refresh();
}

function transferIdentity(){
  const J=policy=>`<i>J</i><sub>ν</sub>(${policy})`;
  const target=J('<i>P</i><sub>k</sub><sup>⋆</sup>'),teacher=J('<i>π</i><sub>T</sub>'),student=J('<i>π</i><sub>θ</sub>');
  return `<section class="identity">
    <p>${t('Write J for expected return over tasks drawn from ν. The student beats the teacher exactly when the net selection gain exceeds the transfer gap.','用 J 表示在任务分布 ν 上的期望回报。当且仅当净筛选增益大于迁移差距，学生才会超越教师。')}</p>
    <div class="math-line"><span class="after">${netSymbol} = ${target} − ${teacher}</span>
      <span class="distill-term">${gapSymbol} = ${target} − ${student}</span></div>
    <div class="math-line">${student} − ${teacher} = <span class="after">${netSymbol}</span> − <span class="distill-term">${gapSymbol}</span></div>
  </section>`;
}
function theoryMap(){
  const steps=[
    [t('Discovery','记忆发现'),t('Which tasks can memory help solve?','哪些任务有机会通过记忆得到改进？'),[
      [17,'A.1',t('On a binary task, the teacher’s gain is the probability that memory corrects a failure minus the probability that it spoils a success. A task enters training only if the teacher also finds a valid improvement within the budget.','二值任务上，记忆带来的净收益等于纠正原有失败的概率，减去把原有成功变成失败的概率。要让任务进入训练集，教师还须在预算内找到有效改进。')]
    ]],
    [t('Selection','轨迹筛选'),t('How does first improvement reweight the teacher’s trajectories?','为什么只取首次改进就能改变轨迹分布？'),[
      [18,'A.2.1',t('For a fixed task and parent score, independent retries increase the chance of finding a qualifying trajectory. Conditional on a hit, its distribution is independent of the attempt limit. Lemma A.1 also gives the expected sampling cost.','固定任务和父模型得分后，独立重试能提高命中机会。一旦命中，首条合格轨迹的条件分布与尝试上限无关。引理 A.1 还给出所需的平均采样次数。')],
      [19,'A.2.2',t('Averaging over parent scores gives Proposition 3.1. Higher returns receive at least as much weight. On each task with a positive chance of retention, the selected mean is at least the teacher’s mean with invalid attempts scored at the minimum.','对父模型的不同得分取平均，得到命题 3.1。回报越高，筛选权重越大或保持不变。将无效尝试按最低分计后，在每个有机会入选的任务上，入选轨迹的平均回报不低于教师的平均回报。')],
      [20,'A.2.3',t('With partial credit, extra attempts can change the mix of returns, as in the example above. On a binary task, valid successes have equal weight. The budget can still change which tasks enter the dataset.','有部分得分时，增加采样次数可以改变入选回报的分布，如上面的算例。在二值任务上，同一任务的有效成功轨迹权重相同，但预算仍会改变哪些任务进入训练集。')]
    ]],
    [t('Distillation','离线蒸馏'),t('When does the student surpass the teacher?','学生何时能超越教师？'),[
      [21,'A.3.1',t('With full supervision and equal trajectory weights, SFT minimizes the forward KL divergence from the selected trajectories to the memory-free student.','移除记忆后，若完整监督且每条轨迹等权，SFT 对应最小化从入选轨迹分布到无记忆学生轨迹分布的前向 KL 散度。')],
      [22,'A.3.2',t('The reference target uses the selected distribution on tasks that can yield a sample, and the parent elsewhere. Compared with the original teacher over all tasks, the net gain can be negative. Theorem 3.2 compares that gain with the transfer gap on the same task distribution and in the same environment.','参考目标在有机会入选的任务上采用筛选分布，其余任务沿用父模型。与原始教师在所有任务上的回报相比，净筛选增益可能为负。定理 3.2 在相同任务分布和环境下，将这项增益与迁移差距比较。')],
      [23,'A.3.3',t('The return range and the mean total variation distance bound the transfer gap. Limited task coverage, masked tokens and changes in decoding or environment can all limit what the training loss tells us about student return.','回报范围和平均总变差距离可以约束迁移差距。任务覆盖有限、部分词元不参与监督、解码或环境变化，都会限制从训练损失推断学生回报的能力。')]
    ]],
    [t('Action values','动作价值'),t('What can the student reproduce when it acts on its own?','哪些优势能在学生自己行动时重现？'),[
      [24,'A.4.1',t('Proposition A.4 follows the histories the student actually visits. It separates the value gained by favoring better actions at each decision from the error in imitating the selected actions.','命题 A.4 沿着学生实际访问的历史，逐步区分两项影响。一项来自筛选后更常选择高价值动作，另一项来自学生模仿这些动作时的误差。')],
      [25,'A.4.2',t('For binary returns with a floor of one and all successes valid, the spread in action values determines the one-step gain. With stochastic outcomes, some of the selected return can come from luck, even under perfect imitation.','当回报为二值、下限为 1 且所有成功均有效时，动作价值的方差与教师成功率决定单步收益。在随机环境里，部分高回报来自偶然成功，即使精确模仿也未必能重现。')]
    ]],
    [t('Iteration','多轮迭代'),t('Which improvements carry over to the next round?','哪些改进能带到下一轮？'),[
      [26,'A.5',t('A teacher must qualify before distillation. A student then replaces the parent only if it passes validation against that parent. Surpassing the teacher is not required. The bound on the remaining validation gap assumes fixed scores for each policy.','教师须先通过验证才进入蒸馏。学生与父模型相比通过验证后，才成为下一轮的父模型。学生无需超过教师。剩余验证差距的界假定每个策略的验证得分固定。')],
      [31,'D',t('The empirical comparison tracks accepted updates. A measured student–teacher gap alone cannot separate the selection gain from the transfer gap.','论文在已接受的更新上比较教师和学生。仅从学生与教师的实测成绩差，无法分别估计净筛选增益和迁移差距。')]
    ]]
  ];
  return `<div class="theory-map">
    <div class="heading"><h3>${t('How the argument fits together','理论推导脉络')}</h3>
      <button id="toggle-map"></button></div>
    ${steps.map(([stage,question,links],i)=>`<details id="proof-${i+1}">
      <summary><span>A.${i+1}</span><b>${stage}</b><strong>${question}</strong></summary>
      <div class="proof">${links.map(([p,num,copy])=>`<div>${pdf(p,num)}<p>${copy}</p></div>${num==='A.3.2'?transferIdentity():''}`).join('')}</div>
      </details>`).join('')}
  </div>`;
}
