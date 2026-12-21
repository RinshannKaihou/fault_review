'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('graph').textContent);
const {records, ontology, catalog} = data;
const {relations,groups} = ontology;
const modules = Object.assign({}, ...groups.map(g => g.modules));
const lane = Object.fromEntries(groups.map(g=>[g.id,g]));
const byId = new Map(records.map(r=>[r.id,r]));
const total = records.length;
const embedded=data.site && window.parent!==window;
const ready=records.filter(g=>g.state==='ready');
const labels={basic:'基础图',ready:'精细图',partial:'字段不齐',stale:'精细图已过期'};
const moduleGroup=Object.fromEntries(groups.flatMap(g=>Object.keys(g.modules).map(m=>[m,g.id])));
const matchedModules=g=>[...g.basic.cause.modules,...g.basic.effect.modules,...g.nodes.map(n=>n.module)];
const tallies=Object.fromEntries(Object.keys(labels).map(k=>[k,records.filter(g=>k==='stale'?g.stale:g.state===k).length]));
const tagValues=(g,side)=>unique(side==='cause'?g.cause.map(c=>c.subsystem):g.effects).filter(Boolean);
const statusLabel=g=>labels[g.state];
const cssMuted = '#5a687c';
const html = s => String(s ?? '').replace(/[&<>"']/g, x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[x]);
const unique = a=>[...new Set(a)];
const allEdges = records.flatMap(g=>g.edges.map((e,i)=>({g,e,i,a:g.nodes[e.from],b:g.nodes[e.to]})));
const branched = g => g.nodes.some((_,i)=>g.edges.filter(e=>e.from===i && relations[e.type]!=='action').length>1);
const typeNames = {all:"全部关系",flow:"传播",possible:"可能",action:"检测与处置"};
const keys = ['state','q','mod','vis','conf','branch','kind','cross','a','b','cause','effect','id','e','dir','focus','layer'];
const search = new Map(records.map(g=>[g.id, [g.id,g.title,g.name,g.mechanism,g.phenomenon,
  g.limit,...Object.values(g.texts),g.vis,...g.effects,...g.cause.flatMap(c=>Object.values(c)),
  ...g.nodes.map(n=>n.label),...matchedModules(g).flatMap(m=>[modules[m],lane[moduleGroup[m]].label])].join(' ').toLowerCase()]));
const dot = id=>`<i class="dot" style="--col:${lane[id].color}"></i>`;
const badge = g=>`<span class="badge ${html(g.confidence)}">${html(g.confidence)}</span>`;
const button = (k,v,label,active)=>`<button data-${k}="${v}" aria-pressed="${!!active}">${label}</button>`;
const info = m=>`<p class="small">${m}</p>`;
const controls = ['state','q','mod','vis','conf','branch'];
let s, visible, chosen, examplesLimit = 6;
let containerWatcher, pageIndex=0;
const pageSize=40;
const number=n=>n.toLocaleString('en-US');
function openSource(g){
  if(embedded)return '<button class="link" data-source="1">查看站内原始条目 ↗</button>';
  if(data.site)return `<a target="_blank" rel="noopener" href="index.html#q=${g.id}&e=${g.repo}/${g.local_id || g.id}">查看站内原始条目 ↗</a>`;
  return `<a href="${html(data.rootPath||'../..')}/${g.file}" target="_blank" rel="noopener">${g.file} ↗</a>`;
}
function notifyHost(replace){
  if(embedded)window.dispatchEvent(new CustomEvent('lifecycle-change',{detail:{replace}}));
}
function initialHash(){
  const breadth=g=>unique(g.nodes.map(n=>n.group)).length;
  const example=ready.reduce((best,g)=>!best||breadth(g)>breadth(best)?g:best,null);
  return example?'#id='+example.id+'&e=0':'#kind=catalog';
}
function readGraph(){
  const filters=new URLSearchParams();
  for(const k of keys)if(s[k] && !['id','e','focus','dir','layer'].includes(k))filters.set(k,s[k]);
  return {hash:location.hash, scope:'#'+(filters.toString()||'kind=catalog'),
    ids:visible.cases.map(g=>g.id), selected:chosen?.id||''};
}
function restore(hash){
  history.replaceState(null,'',hash?.startsWith('#')?hash:initialHash());
  render();
}
function init(){
  for(const g of groups){
    const box=document.createElement('optgroup');box.label=g.label;
    box.append(new Option(g.label+' · 全部',g.id));
    for(const [id,t] of Object.entries(g.modules))box.append(new Option(t,id));
    $('mod').append(box);
  }
  for(const v of unique(records.map(g=>g.vis)))$('vis').append(new Option(v,v));
  for(const c of unique(records.map(g=>g.confidence)))$('conf').append(new Option(c,c));
  for(const [v,t] of Object.entries(labels)){
    const n=tallies[v];
    // A saved scope can become empty after review. Keep it selectable by URL
    // so a search restricted to that scope never expands to the entire catalog.
    const option=new Option(t+' · '+number(n),v);
    option.disabled=!n;
    $('state').append(option);
  }
  $('base').textContent=ready.length===total
    ?`${number(total)} 张精细图 · ${number(allEdges.length)} 条关系`
    :`${number(total)} 条 · ${number(tallies.basic)} 仅基础 · ${number(ready.length)} 精细 · ${tallies.partial} 缺项`;
  $('footer').textContent=`只读快照 · ${data.sources.map(x=>x.split(' ')[1].slice(0,7)).join(' / ')}　·　${ready.length} 个精细图 · ${allEdges.length} 条关系`;
  $('description').innerHTML=`<h1>这张图怎样生成？</h1>
    <p>共 ${number(total)} 条活跃故障，其中 ${number(ready.length)} 条有精细图。点“对照基础图”可查看同一条记录的原因和影响原文。${tallies.basic?`另有 ${number(tallies.basic)} 条仅展示基础图。`:''}${tallies.partial?`${number(tallies.partial)} 条字段不齐。`:''}</p>
    <h3>01　编目与基础图</h3>
    <p>编目分布按案例统计原因子系统和影响对象。一个案例可以有多个标签，标签之间不推断顺序。基础图直接展示原因、影响原文及明确对应的模块。未定位的标签保留原词，缺失的一侧留空。</p>
    <p>有分支、传播方向和措施类型只用于精细图。模块检索同时匹配明确映射的标签和精细图节点。</p>
    <h3>02　构建校验</h3>
    <p>${records.reduce((n,g)=>n+g.nodes.length,0)} 个状态 · ${allEdges.length} 条关系 · ${allEdges.reduce((n,x)=>n+x.e.refs.length,0)} 处引文。构建程序核对源文件摘要、字段原句、节点身份、连接和方向。引文匹配只能证明可回溯，不能证明推断正确。</p>
    <h3>03　按关系聚合</h3>
    <p>全景按两端模块所属的领域汇总，包含同域关系。一条案例可以贡献多条关系。选中色带后，案例列表按编号去重。不同案例的边不会合成一条路径。</p>
    <p>传播包含触发、导致与表现。“可能”单列未证实后果。检测、规避和修复从问题指向措施。单条视图保留完整上下文，虚线代表可能，蓝色线指向措施。</p>
    <p>verified 与 documented 沿用编目置信度，分别表示编目标记已验证或有文档记载。speculative 表示编目中的推测。标签不等于本次重新复现，也不向每条边传递。</p>
    <h3>来源与使用</h3><p>导出 JSON 会保存所选范围内所有案例的图谱数据及命中关系。新案例随编目自动更新基础图。需要细分传播时，另行抽取并复核原句。原文有变动的精细图自动回落到当前编目。</p>
    <pre>${html(data.sources.join('\n'))}</pre>${data.site?'':'<a target="_blank" rel="noopener" href="README.md">使用说明</a><a target="_blank" rel="noopener" href="EXTRACT.md">抽取约定</a><a target="_blank" rel="noopener" href="ontology.json">模块词表</a>'}`;
  if(data.docsPath){
    for(const a of $('description').querySelectorAll('a'))a.href=data.docsPath+'/'+a.getAttribute('href');
  }
  $('help').onclick=()=>$('about').showModal();
  $('export').onclick=download;
  $('reset').onclick=()=>go({},false,true);
  for(const k of controls)$(k).addEventListener(k==='q'?'input':'change',()=>{
    const val=k==='branch'?($('branch').checked?'1':''):$(k).value;
    const unavailable=k==='state'&&val!=='ready';
    const clearType=k==='branch'&&val&&s.state!=='ready';
    go({[k]:val,a:'',b:'',id:'',e:'',focus:'',layer:'',...(unavailable?{branch:'',kind:'catalog',cross:''}:{}),...(clearType?{state:''}:{})},k==='q');
  });
  window.addEventListener('popstate',render);
  window.addEventListener('hashchange',render);
  document.addEventListener('click',onClick);
  if(location.hash)render();else restore('');
  window.lifecycleBridge={read:readGraph,restore};
}
function go(patch,replace=false,reset=false){
  const next={...(reset?{}:s),...patch},params=new URLSearchParams();
  keys.forEach(k=>{if(next[k]!=='' && next[k]!=null)params.set(k,next[k])});
  const hash='#'+(params.toString()||'kind=catalog');
  history[replace||embedded?'replaceState':'pushState'](null,'',hash);
  render();
  notifyHost(replace);
}
function matches(g,terms){
  return (!s.state || g.state===s.state || (s.state==='stale'&&g.stale)) && (!s.mod || matchedModules(g).some(m=>moduleGroup[m]===s.mod||m===s.mod))
    && (!s.vis || g.vis===s.vis) && (!s.conf || g.confidence===s.conf)
    && (!s.branch || branched(g)) && terms.every(t=>search.get(g.id).includes(t));
}
function selection(){
  const terms=s.q.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const population=records.filter(g=>matches(g,terms));
  const eligible=new Set(population.filter(g=>['cause','effect'].every(k=>!s[k]||tagValues(g,k).includes(s[k]))));
  const base=allEdges.filter(x=>eligible.has(x.g)&&(s.kind==='catalog'||s.kind==='all'||relations[x.e.type]===s.kind)
    && (!s.cross||x.a.group!==x.b.group));
  const picked=base.filter(x=>(!s.a||x.a.group===s.a)&&(!s.b||x.b.group===s.b));
  const hits=new Map();
  for(const x of picked){
    if(!hits.has(x.g))hits.set(x.g,[]);
    hits.get(x.g).push(x);
  }
  const byRelation=s.kind!=='catalog';
  const cases=byRelation?[...hits.keys()]:[...eligible];
  return {base,picked,cases,hits,population};
}
function render(){
  containerWatcher?.disconnect();
  $('tooltip').hidden=true;
  examplesLimit=6;
  const args=new URLSearchParams(location.hash.slice(1));
  s=Object.fromEntries(keys.map(k=>[k,args.get(k)||'']));
  for(const k of ['state','mod','vis','conf']){
    if(!Array.from($(k).options).some(o=>o.value===s[k]))s[k]='';
    $(k).value=s[k];
  }
  for(const k of ['a','b'])if(!Object.hasOwn(lane,s[k]))s[k]='';
  if(!Object.hasOwn(typeNames,s.kind))s.kind=s.a||s.b||s.cross?'all':'catalog';
  if(s.kind==='catalog')s.a=s.b=s.cross='';
  if(!byId.has(s.id))s.id='';
  $('q').value=s.q;
  $('branch').checked=!!s.branch;
  visible=selection();
  chosen=visible.cases.find(g=>g.id===s.id);
  document.querySelectorAll('nav button').forEach(b=>{
    b.setAttribute('aria-pressed', String(b.dataset.mode===(chosen?'case':s.kind==='catalog'?'catalog':'all')));
    b.disabled=b.dataset.mode==='case'&&!visible.cases.length;
  });
  pageIndex=chosen?Math.floor(visible.cases.indexOf(chosen)/pageSize):0;
  side();
  if(chosen)story(chosen);
  else if(s.kind==='catalog')catalogOverview();
  else overview();
}
function side(){
  const filtered=s.a||s.b||s.cause||s.effect;
  const kindHint=[s.kind!=='catalog'&&s.kind!=='all'?typeNames[s.kind]:'',s.cross?'仅跨领域':''].filter(Boolean);
  const desc=[s.cause&&'原因 · '+html(s.cause),s.effect&&'影响 · '+html(s.effect),
    (s.a||s.b)&&`${lane[s.a]?.label||'任意来源'} → ${lane[s.b]?.label||'任意去向'}`].filter(Boolean).join('　')||
    (s.kind==='catalog'?'点案例看原因和影响，精细图可逐边溯源。':'仅显示有匹配关系的精细图。');
  const prevScroll=$('cases').scrollTop;
  const pages=Math.ceil(visible.cases.length/pageSize);
  const start=pageIndex*pageSize;
  const pagination=pages>1?`<div class="row pages"><small>${start+1}–${Math.min(start+pageSize,visible.cases.length)} / ${number(visible.cases.length)}</small>
      <div class="stepper"><button class="quiet" data-page="-1" aria-label="前一页" ${pageIndex?'':'disabled'}>‹</button>
      <button class="quiet" data-page="1" aria-label="后一页" ${pageIndex+1<pages?'':'disabled'}>›</button></div></div>`:'';
  $('state').value=s.state;
  $('sidehead').innerHTML=`<div class="row"><h2>匹配案例<span>${visible.cases.length}</span></h2><small>${visible.hits.size} 条精细图</small></div>
    ${info((kindHint.length?kindHint.join(' · ')+'　':'')+desc+(filtered?'　<button class="link" data-clear="1">清除选择</button>':''))}${pagination}`;
  $('cases').innerHTML=visible.cases.slice(start,start+pageSize).map(g=>{
    const hits=visible.hits.get(g)||[];
    const domains=unique(g.nodes.map(n=>n.group));
    return `<button data-id="${g.id}" class="${g===chosen?'current':''}" aria-current="${g===chosen?'true':'false'}">
      <span class="row"><span class="mono">${g.id}</span>${badge(g)}</span>
      <strong>${html(g.title)}</strong>
      <span class="meta">${g.state==='ready'?`精细图　${domains.map(dot).join('')} ${domains.length} 个领域　·　${hits.length===g.edges.length?g.edges.length+' 条关系':'命中 '+hits.length+' / '+g.edges.length+' 条'}${branched(g)?'　·　分支':''}`:`${statusLabel(g)}　·　${html(g.vis)}`}</span>
    </button>`;
  }).join('')||'<div class="empty">暂无匹配案例</div>';
  const list=$('cases'),active=list.querySelector('.current');
  if(chosen&&active){
    list.scrollTop=prevScroll;
    if(active){
      const top=active.getBoundingClientRect().top-list.getBoundingClientRect().top;
      if(top<0||top+active.offsetHeight>list.clientHeight)list.scrollTop+=top-10;
    }
  }else list.scrollTop=0;
}
// Catalog counts use distinct IDs, never the number of labels or detailed edges.
function distribution(side,title){
  const other=side==='cause'?'effect':'cause';
  const counts=new Map();
  for(const g of visible.population){
    if(s[other]&&!tagValues(g,other).includes(s[other]))continue;
    for(const tag of tagValues(g,side))counts.set(tag,(counts.get(tag)||0)+1);
  }
  const rows=[...counts].sort((a,b)=>b[1]-a[1]);
  const maximum=rows[0]?.[1]||1;
  const row=([tag,count])=>`<button class="tagBar" data-tag="${side}" data-value="${html(tag)}"
    aria-pressed="${tag===s[side]}" title="${html(tag)} · ${count} 条">
    <span>${html(tag)}</span><i><b style="width:${count/maximum*100}%"></b></i><code>${number(count)}</code></button>`;
  const selected=rows.findIndex(r=>r[0]===s[side]);
  if(selected>=10)rows.splice(9,0,rows.splice(selected,1)[0]);
  return `<section class="tagCol ${side}"><div class="row"><h2>${title}</h2><small>${rows.length} 类</small></div>
    ${rows.slice(0,10).map(row).join('')}
    ${rows.length>10?`<details><summary>其余 ${rows.length-10} 类</summary>${rows.slice(10).map(row).join('')}</details>`:''}
    ${!rows.length?info("没有可用的对象标签"):''}</section>`;
}
function catalogOverview(){
  const count=visible.cases.length;
  const selected=['cause','effect'].filter(k=>s[k]);
  $('workspace').innerHTML=`<div class="panel" id="distribution">
    <div class="topline"><div><h1>原因与影响的编目分布</h1>
    <p>点任一标签，另一列会更新为同一批案例的分布。两列各选一项可查看交集。</p></div></div>
    <div id="flow">
      <div class="row rule"><div class="stat"><span><b>${number(count)}</b> 条故障</span>${['basic','ready','partial'].map(k=>{
        const n=visible.cases.filter(g=>g.state===k).length;
        return n?`<span><b>${number(n)}</b> ${labels[k]}</span>`:'';
      }).join('')}</div>
      ${count?'<button class="quiet" data-mode="case">打开首条案例 →</button>':''}</div>
      ${selected.length?`<div class="tagChips">${selected.map(k=>`<button data-tag="${k}" data-value="${html(s[k])}">${k==='cause'?'原因':'影响'} · ${html(s[k])} ×</button>`).join('')}</div>`:''}
      ${count?`<div class="tagColumns">${distribution('cause','原因子系统')}${distribution('effect','影响对象')}</div>
        <p class="small">每列以本列最大值为基准。同一案例可以有多个标签，各标签内按编号去重。数量反映编目收录情况。</p>`:
        '<div class="empty"><h2>没有匹配的案例</h2><p>可取消部分筛选，或回到全部案例。</p><button class="quiet" data-reset="1">清空全部条件</button></div>'}
    </div></div>`;
}

function overview(){
  const heading=`<div class="topline"><div><h1>精细图的传播与处置</h1>
    <p>仅计入逐边复核的精细图。带宽表示关系条数，点色带或领域筛选案例。</p></div>
    <div class="btns">${Object.entries(typeNames).map(([k,t])=>button('kind',k,t,(s.kind||'all')===k)).join('')}</div></div>
    <div class="row rule"><div class="stat"><span><b>${visible.base.length}</b> 条关系</span><span><b>${unique(visible.base.map(x=>x.g)).length}</b> 个案例</span><span>每例可有多条关系</span></div>
      <label class="toggle"><input id="cross" type="checkbox" ${s.cross?'checked':''}>只看跨领域</label></div>`;
  $('workspace').innerHTML=`<div class="panel">${heading}<div id="flow"></div><div id="scope"></div><div id="examples"></div></div>`;
  $('cross').onchange=()=>go({cross:$('cross').checked?'1':'',a:'',b:''});
  if(!visible.base.length){
    $('flow').innerHTML='<div class="empty"><h2>没有符合条件的关系</h2><p>可移除模块、搜索词或关系类型，再查看其余先例。</p><button class="quiet" data-reset="1">清空全部条件</button></div>';
    $('scope').hidden=true;
    return;
  }
  watch($('flow'),drawFlow);
  const scoped=s.a||s.b;
  const label=scoped?`${lane[s.a]?.label||'任意来源'} → ${lane[s.b]?.label||'任意去向'}`:'全部流向';
  $('scope').innerHTML=`<div><strong>${label}</strong>　<small>${visible.picked.length} 条关系 / ${visible.hits.size} 个成图案例</small></div>
    ${scoped?'<button data-clear="1">清除选择 ×</button>':''}${visible.cases.length?'<button class="toList" data-list="1">查看案例列表</button><button data-mode="case">打开第一条路径 →</button>':''}`;
  samples();
}
function samples(){
  const items=visible.picked;
  $('examples').innerHTML=`<div class="row"><h2>关系明细</h2><small>选择任意一行查看原文</small></div>`+
    items.slice(0,examplesLimit).map(x=>`<button class="pair" data-id="${x.g.id}" data-index="${x.i}">
      <code>${x.g.id}</code><span>${dot(x.a.group)}${html(x.a.label)}</span>
      <span class="verb ${relations[x.e.type]}">${x.e.type} →</span>
      <span>${dot(x.b.group)}${html(x.b.label)}</span><em>›</em></button>`).join('')+
    (items.length>examplesLimit?`<button class="more" data-more="1">显示更多　${examplesLimit} / ${items.length} ↓</button>`:'');
}
function watch(container,fn){
  let width=container.clientWidth;
  fn(width);
  containerWatcher=new ResizeObserver(()=>{
    if(width!==container.clientWidth&&container.isConnected){
      width=container.clientWidth;
      fn(width);
    }
  });
  containerWatcher.observe(container);
}
function download(){
  const subset={...data,records:visible.cases,query:s,matched:visible.picked.map(x=>({id:x.g.id,edge:x.i}))};
  const blob=new Blob([JSON.stringify(subset,null,2)],{type:'application/json'});
  const link=document.createElement('a');
  link.href=URL.createObjectURL(blob);
  link.download='fault-graphs-'+visible.cases.length+'.json';
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
function showCase(id,idx){
  const g=byId.get(id)||visible.cases[0];if(!g)return;
  const e=idx??visible.picked.find(x=>x.g===g)?.i??0;
  go({id:g.id,e:g.state==='ready'?String(e):'',focus:'',layer:''});
  window.scrollTo(0,0);
}
function onClick(event){
  const b=event.target.closest('button');if(!b||b.disabled)return;
  const a=b.dataset;
  if(a.id)showCase(a.id,a.index);
  else if(a.mode==='all'||a.mode==='catalog'){
    const all=a.mode==='all';
    const preserve=all&&s.kind!=='catalog';
    go({kind:all?(preserve?s.kind:'all'):'catalog',id:'',e:'',focus:'',layer:'',
        ...(!preserve?{a:'',b:'',cross:''}:{}),...(all&&s.state!=='ready'?{state:''}:{})});
    window.scrollTo(0,0);
  }
  else if(a.mode==='case'&&!chosen)showCase(visible.cases[0]?.id);
  else if(a.source && chosen)window.dispatchEvent(new CustomEvent('lifecycle-entry',{detail:{id:chosen.id}}));
  else if(a.page){
    pageIndex+=Number(a.page);
    side();
    $('cases').scrollTop=0;
  }
  else if(a.kind)go({kind:a.kind,a:'',b:''});
  else if(a.reset)go({},false,true);
  else if(a.clear)go({a:'',b:'',cause:'',effect:'',id:'',e:'',focus:'',layer:''});
  else if(a.layer)go({layer:a.layer==='basic'?'basic':''});
  else if(a.similar){go({kind:'catalog',[a.similar]:a.value},false,true);window.scrollTo(0,0)}
  else if(a.tag)go({[a.tag]:s[a.tag]===a.value?'':a.value,id:'',e:'',focus:'',layer:'',kind:'catalog'});
  else if(a.list)$('sidehead').scrollIntoView({block:'start'});
  else if(a.more){examplesLimit+=24;samples()}
  else if(a.edge!=null)selectEdge(Number(a.edge));
  else if(a.node!=null)selectNode(Number(a.node));
  else if(a.dir)traceDirection(a.dir);
  else if(a.step){
    const index=visible.cases.indexOf(chosen)+Number(a.step);
    if(visible.cases[index])showCase(visible.cases[index].id);
  }
}


// Build a two-column weighted graph of adjacent states. Each underlying edge is counted once.
function drawFlow(w){
  const chart=$('flow'),tip=$('tooltip'),narrow=w<600;
  if(w<120)return;
  const pairs=new Map();
  for(const x of visible.base){
    const id=x.a.group+'-'+x.b.group;
    if(!pairs.has(id))pairs.set(id,{a:x.a.group,b:x.b.group,items:[]});
    pairs.get(id).items.push(x);
  }
  const links=[...pairs.values()];
  const maxRows=Math.max(...['a','b'].map(k=>unique(links.map(l=>l[k])).length));
  const h=Math.min(465,Math.max(240,maxRows*(narrow?66:68)));
  const pad=narrow?75:Math.min(152,Math.round(w*.19)), bar=narrow?10:13, gap=narrow?34:36;
  const x0=pad+bar,x1=w-pad-bar;
  const pitch=(h-gap*(maxRows-1))/visible.base.length;
  const endpoints=[];
  for(const k of ['a','b']){
    const available=groups.filter(g=>links.some(l=>l[k]===g.id));
    let pos=38+(maxRows-available.length)*gap/2;
    for(const g of available){
      const bands=links.filter(l=>l[k]===g.id).sort((c,d)=>{
        const opposite=k==='a'?'b':'a';
        return groups.indexOf(lane[c[opposite]])-groups.indexOf(lane[d[opposite]]);
      });
      const start=pos;
      for(const l of bands){l[k+'y']=pos;pos+=l.items.length*pitch}
      endpoints.push({k,id:g.id,y:start,hh:pos-start,n:bands.reduce((r,l)=>r+l.items.length,0)});
      pos+=gap;
    }
  }
  const selected=l=>(!s.a||l.a===s.a)&&(!s.b||l.b===s.b);
  const endpointTitle=t=>t.k==='a'?lane[t.id].label+' → 全部':'全部 → '+lane[t.id].label;
  const matchTitle=l=>lane[l.a].label+' → '+lane[l.b].label;
  const center=(w/2);
  const summary=list=>`${list.length} 条关系 · ${unique(list.map(x=>x.g)).length} 个案例`;
  const svg=[`<svg class="canvas" width="${w}" height="${h+60}" viewBox="0 0 ${w} ${h+60}" xmlns="http://www.w3.org/2000/svg" role="group" aria-label="有向关系分布图，聚焦后按回车筛选">
    <g fill="${cssMuted}" font-size="13"><text x="0" y="17">起点领域</text><text x="${w-1}" y="17" text-anchor="end">终点领域</text>
    <text x="${center}" y="17" text-anchor="middle">${narrow?'→':'关系方向　→'}</text></g>`];
  svg.push('<defs>'+links.map((l,i)=>`<linearGradient id="band${i}"><stop stop-color="${lane[l.a].color}"/><stop offset="100%" stop-color="${lane[l.b].color}"/></linearGradient>`).join('')+'</defs>');
  // Give narrow bands a transparent hit target. Keep preserved scope visible when hovering.
  svg.push(...links.map((l,i)=>{
    const t=l.items.length*pitch, a=l.ay,b=l.by;
    const d=`M${x0},${a} C${center},${a} ${center},${b} ${x1},${b} v${t} C${center},${b+t} ${center},${a+t} ${x0},${a+t} Z`;
    const label=matchTitle(l)+' '+summary(l.items);
    return `<g class="ribbon" role="button" tabindex="0" aria-pressed="${!!(s.a&&s.b&&selected(l))}" aria-label="${label}" data-r="${i}"><path d="${d}" fill="url(#band${i})" stroke="transparent" stroke-width="${Math.max(0,6-t)}"/></g>`;
  }));
  svg.push(...endpoints.map((t,i)=>{
    const g=lane[t.id],left=t.k==='a',x=left?pad:x1,y=t.y+t.hh/2;
    const textX=left?pad-10:x1+bar+10,anchor=left?'end':'start';
    return `<g class="end" data-t="${i}" role="button" aria-pressed="${s[t.k]===g.id}" tabindex="0" aria-label="${endpointTitle(t)}，${t.n} 条关系">
      <rect x="${left?0:x1}" width="${pad+bar}" y="${y-Math.max(34,t.hh)/2}" height="${Math.max(34,t.hh)}" fill="transparent"/>
      <rect x="${x}" y="${t.y}" width="${bar}" height="${Math.max(.8,t.hh)}" rx="${Math.min(3,t.hh/3)}" fill="${g.color}"/>
      <text x="${textX}" y="${y-1}" text-anchor="${anchor}" fill="#152942" font-size="${narrow?13:15}" font-weight="620">${g.label}</text>
      <text x="${textX}" y="${y+17}" text-anchor="${anchor}" fill="${g.color}" font-size="13" font-family="monospace">${t.n} 条</text></g>`;
  }));
  chart.innerHTML=svg.join('')+'</svg>';
  const ribbons=chart.querySelectorAll('.ribbon'), ends=chart.querySelectorAll('.end');
  function paint(pred){
    const test=pred||selected,active=pred||s.a||s.b;
    ribbons.forEach((el,i)=>el.style.opacity=!active?'.46':test(links[i])?'.82':'.07');
    ends.forEach((el,i)=>{
      const t=endpoints[i];
      el.style.opacity=links.some(l=>l[t.k]===t.id&&test(l))?'1':'.35';
    });
  }
  function bindTarget(el,label,items,pred,patch){
    function enter(ev){
      paint(pred);
      tip.innerHTML=`<strong>${label}</strong>${summary(items)}　点击筛选`;
      tip.hidden=false;
      const rect=el.getBoundingClientRect();
      tip.style.left=Math.max(10,Math.min(window.innerWidth-tip.offsetWidth-12,(ev.clientX||rect.x)+16))+'px';
      tip.style.top=Math.max(8,Math.min(window.innerHeight-tip.offsetHeight-10,(ev.clientY||rect.y)+18))+'px';
    }
    function leave(){paint();tip.hidden=true}
    el.onpointermove=enter;el.onpointerleave=leave;el.onfocus=enter;el.onblur=leave;
    el.onclick=()=>{leave();go(patch)};
    el.onkeydown=ev=>{if(['Enter',' '].includes(ev.key)){ev.preventDefault();el.onclick()}};
  }
  ribbons.forEach((el,i)=>{
    const l=links[i];
    bindTarget(el,matchTitle(l),l.items,p=>p===l,s.a===l.a&&s.b===l.b?{a:'',b:''}:{a:l.a,b:l.b});
  });
  ends.forEach((el,i)=>{
    const t=endpoints[i],pred=l=>l[t.k]===t.id;
    bindTarget(el,endpointTitle(t),links.filter(pred).flatMap(l=>l.items),pred,
      {a:'',b:'',[t.k]:s[t.k]===t.id&&!s[t.k==='a'?'b':'a']?'':t.id});
  });
  paint();
}


// A case is the only namespace in which reachability is defined.
const fieldNames={'cause.behavior':'原因描述','effect.detail':'影响详情','original.mechanism':'原始机制',
  'original.trigger_surface':'触发条件','original.behavior':'行为表现','original.signature':'观测特征',
  'original.repro':'复现线索','mitigation.detect':'检测记录','mitigation.fix':'处置记录'};
function originalFields(g,keys=Object.keys(g.texts)){
  return '<div class="fields">'+keys.map(path=>
    `<div><h2>${fieldNames[path]||html(path)} <code>${html(path)}</code></h2><p>${html(g.texts[path])}</p></div>`).join('')+'</div>';
}
function basicSide(g,side){
  const cause=side==='cause', item=g.basic[side];
  const heading=cause?'编目原因':'影响表现';
  const tags=tagValues(g,side);
  const detail=cause?unique(g.cause.map(c=>[c.stack,c.component].filter(x=>x&&x!=='待定').join(' / '))).join('、'):g.vis;
  const name=tags.length?tags.join('、'):'对象未标注';
  return `<section class="basicSide ${side} ${item.field?'':'missing'}">
    <div class="basicCaption"><span>${heading}</span><code>${html(item.field||'原文缺失')}</code></div>
    <h2>${html(name)}</h2><div class="objectDetail">${html(detail)}</div>
    <div class="moduleNames">${item.modules.map(m=>`<span>${dot(moduleGroup[m])}${modules[m]}</span>`).join('')||
      '<span>未定位到具体模块</span>'}</div>
    ${item.text?`<blockquote>${html(item.text)}</blockquote>`:
      `<p>编目没有提供可用的${cause?'原因':'影响'}正文。保留已有标签，暂不推断。</p>`}
  </section>`;
}
function basicStory(g,header){
  const uncertain=g.confidence==='speculative';
  const fields=['mitigation.detect','mitigation.fix'].filter(k=>g.texts[k]);
  const context=['original.mechanism','original.behavior','original.trigger_surface','original.signature','original.repro']
    .filter(k=>g.texts[k]&&![g.basic.cause.field,g.basic.effect.field].includes(k));
  const tags=['cause','effect'].flatMap(k=>tagValues(g,k).filter(tag=>tag!=='待定').map(tag=>
    `<button data-similar="${k}" data-value="${html(tag)}">${k==='cause'?'同原因':'同影响'} · ${html(tag)} ↗</button>`));
  $('workspace').innerHTML=`<div class="panel" id="story">${header}
    ${g.stale?'<div class="unmapped">原文有更新，已移除旧精细图。以下展示最新编目。</div>':''}
    ${uncertain?'<div class="unmapped">编目标记为推测，原因与影响之间的联系仍需验证。</div>':''}
    <div class="basicGraph ${g.basic.complete?'':'partial'}">
      ${basicSide(g,'cause')}
      <div class="binding" aria-hidden="true"><i></i><span>${g.basic.complete?'同条记录':'缺项'}</span><i></i></div>
      ${basicSide(g,'effect')}
    </div>
    <p class="small basicLegend">两端来自同一条编目。多个对象按原顺序并列展示，未推断中间步骤。</p>
    ${fields.length?`<div class="fields actions">${fields.map(k=>`<div><h2>${fieldNames[k]} <code>${k}</code></h2><p>${html(g.texts[k])}</p></div>`).join('')}</div>`:''}
    ${tags.length?`<div class="tagChips">${tags.join('')}</div>`:''}
    <div class="refs rule">
      <div class="row"><h2>编目原始记录</h2><button class="link" data-mode="catalog">返回编目分布 ↗</button></div>
      <code>${g.repo} / ${g.local_id || g.id}　${html(g.name)}　·　${html(g.confidence)}</code>
      ${openSource(g)}
      ${context.length?`<details class="extract sourceFields"><summary>核对原始说明 · ${context.length} 个字段</summary>
         ${originalFields(g,context)}</details>`:''}
      ${g.sources.map((url,i)=>`<a class="link" href="${html(url)}" target="_blank" rel="noopener noreferrer">来源 ${i+1} ↗</a>`).join('')}
    </div></div>`;
}
function story(g){
  const idx=visible.cases.indexOf(g);
  if(!Number.isInteger(+s.e)||!g.edges[+s.e])s.e='0';
  if(!Number.isInteger(+s.focus)||!g.nodes[+s.focus])s.focus='';
  const dir=s.dir==='back'?'back':'fwd';
  const hits=visible.hits.get(g)||[];
  const extraction={
    id:g.local_id || g.id, nodes:g.nodes.map(n=>[n.module,n.label]),
    edges:g.edges.map(e=>[e.from,e.to,e.type,...e.refs.flatMap(r=>[r.field,r.quote])]), limit:g.limit
  };
  const basicView=g.state!=='ready'||s.layer==='basic';
  const header=`
    <div class="row"><div class="row left"><code>${g.id}</code>${badge(g)}<small>${html(g.vis)} · ${g.edges.length?`精细图 · ${g.nodes.length} 个状态 · ${g.edges.length} 条关系`:statusLabel(g)}</small></div>
    <div class="stepper"><button class="link toList" data-list="1">案例列表</button><button class="quiet" data-step="-1" ${idx?'':'disabled'} aria-label="上一案例">‹</button><small>${idx+1} / ${visible.cases.length}</small><button class="quiet" data-step="1" aria-label="下一案例" ${idx+1<visible.cases.length?'':'disabled'}>›</button></div></div>
    <h1>${html(g.title)}</h1>
    ${g.state==='ready'?`<button class="link layerSwitch" data-layer="${basicView?'detail':'basic'}">${basicView?'查看精细传播路径':'对照基础图'} ↗</button>`:''}
`;
  if(basicView)return basicStory(g,header);
  $('workspace').innerHTML=`<div class="panel" id="story">${header}<p class="desc">${html(g.phenomenon)}</p>
    <div class="traceLabel">
      <div class="btns">${button('dir','fwd','看下游',dir==='fwd')}${button('dir','back','查上游',dir==='back')}</div>
      <small>从上往下读。点状态看路径，点箭头文字看原文。虚线表示可能。</small>
      <button class="quiet" data-full="yes">恢复全图</button>
    </div>
    ${hits.length===g.edges.length?'':info(`筛选命中本例 ${hits.length} 条关系，保留完整路径供核对。命中边为 ${hits.map(x=>`<button class="link" data-edge="${x.i}">#${x.i+1}</button>`).join('、')}`)}
    <div class="casebody"><div id="dag" aria-label="单条有向图"></div><section id="proof" aria-live="polite"></section></div>
    <div class="refs rule">
      <div class="row"><h2>编目原始记录</h2><button class="link" data-mode="${s.kind==='catalog'?'catalog':'all'}">返回${s.kind==='catalog'?'编目分布':'精细流向'} ↗</button></div>
      <code>${html(g.repo)} / ${g.local_id || g.id}　${html(g.name)}　·　${html(g.confidence)}</code>
      ${openSource(g)}
      <details class="extract sourceFields">
        <summary>核对本条编目原文 · ${Object.keys(g.texts).length} 个字段</summary>
        ${originalFields(g)}
      </details>
      <details class="extract">
        <summary>查看本条 Agent 抽取结果 · ${html(g.model)} · JSON</summary>
        <p>节点按数组顺序从 0 编号。每条关系依次列出起点、终点、关系名称、字段和原文。网页按这些数据绘图。</p>
        <pre>${html(JSON.stringify(extraction,null,2))}</pre>
        ${data.site?'':'<a href="EXTRACT.md" target="_blank" rel="noopener">抽取约定 ↗</a> <a href="ontology.json" target="_blank" rel="noopener">模块词表 ↗</a>'}
      </details>
      <p class="small">原因对象　${g.cause.map(c=>html([c.subsystem,c.stack,c.component].join(' / '))).join('、')}</p>
      <p class="small">影响对象　${html(g.effects.join('、'))}　·　保留编目原序</p>
      ${g.sources.map((url,i)=>`<a class="link" href="${html(url)}" target="_blank" rel="noopener noreferrer">来源 ${i+1} ↗</a>`).join('')}
    </div></div>`;
  if(data.docsPath){
    for(const a of document.querySelectorAll('.extract a'))a.href=data.docsPath+'/'+a.getAttribute('href');
  }
  document.querySelector('[data-full]').onclick=()=>{s.focus='';refreshTrace()};
  refreshTrace(false);
}
function persistTrace(){
  const params=new URLSearchParams(location.hash.slice(1));
  for(const k of ['e','focus','dir'])if(s[k]!=='')params.set(k,s[k]);else params.delete(k);
  history.replaceState(null,'','#'+params);
}
function selectEdge(i){
  s.e=String(i);s.focus='';
  refreshTrace();
  $('dag').querySelector(`[data-edge="${i}"]`)?.focus({preventScroll:true});
  if(window.innerWidth<=740)$('proof').scrollIntoView({block:'nearest'});
}
function selectNode(i){
  const back=s.dir==='back',g=chosen;
  s.focus=s.focus===String(i)?'':String(i);
  const cand=g.edges.findIndex(e=>(back?e.to:e.from)===i);
  if(cand>=0)s.e=String(cand);
  else s.e=String(g.edges.findIndex(e=>e.from===i||e.to===i));
  refreshTrace();
  $('dag').querySelector(`[data-node="${i}"]`)?.focus({preventScroll:true});
}
function traceDirection(dir){
  s.dir=dir;
  const edge=chosen.edges[+s.e];
  if(s.focus==='')s.focus=String(dir==='back'?edge.to:edge.from);
  const cand=chosen.edges.findIndex(e=>(dir==='back'?e.to:e.from)===+s.focus);
  if(cand>=0)s.e=String(cand);
  refreshTrace();
}
function pathSet(g){
  if(s.focus==='')return null;
  const back=s.dir==='back',nodes=new Set([+s.focus]),edges=new Set();
  const queue=[+s.focus];
  while(queue.length){
    const here=queue.shift();
    g.edges.forEach((e,i)=>{
      const a=back?e.to:e.from,b=back?e.from:e.to;
      if(a!==here)return;
      edges.add(i);
      if(!nodes.has(b)){nodes.add(b);queue.push(b)}
    });
  }
  return {nodes,edges};
}
function refreshTrace(notify=true){
  persistTrace();
  if(notify)notifyHost(true);
  const g=chosen,idx=+s.e,e=g.edges[idx],trace=pathSet(g);
  const a=g.nodes[e.from],b=g.nodes[e.to];
  document.querySelectorAll('[data-dir]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.dir===(s.dir==='back'?'back':'fwd'))));
  const step=step=>`<button class="quiet" data-edge="${idx+step}" aria-label="${step<0?'上一条关系':'下一条关系'}" ${g.edges[idx+step]?'':'disabled'}>${step<0?'‹':'›'}</button>`;
  const traceText=trace?`<div class="traceNote">从“${html(g.nodes[+s.focus].label)}”${s.dir==='back'?'查上游':'看下游'}，可见 ${trace.edges.size} 条关系。${trace.edges.size?'':'本方向没有更多记录，下方保留相邻关系供参考。'}</div>`:'';
  $('proof').innerHTML=`${traceText}
    <div class="eTitle"><h2>关系证据</h2><div class="stepper">${step(-1)}<code>${idx+1} / ${g.edges.length}</code>${step(1)}</div></div>
    <p class="pairtitle">${html(a.label)} <span>— ${e.type} →</span> ${html(b.label)}</p>
    <p class="small">${dot(a.group)}${modules[a.module]} → ${dot(b.group)}${modules[b.module]}</p>
    ${e.type==='可能'?info('原文或抽取结果存在不确定性，不能当成已验证的后果。'):''}
    ${e.refs.map(r=>{
      const text=[...g.texts[r.field]];
      return `<div><span class="field">${html(r.field)}</span>
        <blockquote>${html(r.quote)}</blockquote>
        ${text.length===r.end-r.start?'':`<details><summary>查看字段上下文</summary><p>${html(text.slice(0,r.start).join(''))}<mark>${html(r.quote)}</mark>${html(text.slice(r.end).join(''))}</p></details>`}
        </div>`;
    }).join('')}
    <div class="note"><b>证据边界</b>${html(g.limit)}</div>
    <p class="small">引文已逐字匹配。图中节点和关系是对原文的解读。</p>`;
  containerWatcher?.disconnect();
  watch($('dag'),w=>drawGraph(w,g,idx,trace));
}
function drawGraph(w,g,idx,trace,compact=false){
  const root=$('dag'),sel=g.edges[idx],n=g.nodes.length;
  if(w<100)return;
  // Levels come solely from the extracted order constraints. Align extra roots to the join.
  const level=Array(n).fill(0);
  for(let i=0;i<n;i++){
    for(const e of g.edges)if(e.from===i)level[e.to]=Math.max(level[e.to],level[i]+1);
  }
  for(let i=n-1;i>=0;i--){
    const targets=g.edges.filter(e=>e.from===i).map(e=>level[e.to]);
    if(targets.length)level[i]=Math.min(...targets)-1;
  }
  const layers=Array.from({length:Math.max(...level)+1},()=>[]);
  level.forEach((l,i)=>layers[l].push(i));
  // Reserve a column for each edge that skips a level, so it never cuts through a node.
  const parents=layers.flat().map(()=>[]);
  const routes=g.edges.map(e=>{
    const route=[e.from];
    for(let l=level[e.from]+1;l<level[e.to];l++){
      const slot=parents.length;
      parents.push([route.at(-1)]);
      layers[l].push(slot);
      route.push(slot);
    }
    parents[e.to].push(route.at(-1));
    return [...route,e.to];
  });
  for(let l=1;l<layers.length;l++){
    const prev=layers[l-1];
    const position=v=>parents[v].length
      ? parents[v].reduce((sum,k)=>sum+prev.indexOf(k),0)/parents[v].length : prev.length;
    layers[l].sort((a,b)=>position(a)-position(b));
  }
  const nodes=[], gap=10,margin=w>390?16:8;
  root.replaceChildren();
  root.style.height='auto';
  const maxCount=Math.max(...layers.map(a=>a.length));
  if(compact || (w-2*margin-(maxCount-1)*gap)/maxCount<108){
    // Preserve a readable alternative when a three-way branch does not fit on a phone.
    root.innerHTML=g.edges.map((e,i)=>`<div class="miniEdge ${i===idx?'sel':''}" style="opacity:${trace && !trace.edges.has(i) ? .5 : 1}">
      <button data-node="${e.from}">${dot(g.nodes[e.from].group)}${html(g.nodes[e.from].label)}</button>
      <button data-edge="${i}">#${i+1}　${e.type} ↓　查看引文</button>
      <button data-node="${e.to}">${dot(g.nodes[e.to].group)}${html(g.nodes[e.to].label)}</button></div>`).join('');
    return;
  }
  let top=16;
  for(const layer of layers){
    const column=Math.min(295,(w-2*margin-(layer.length-1)*gap)/layer.length);
    const left=(w-(column+gap)*layer.length+gap)/2;
    let height=0;
    for(const [col,i] of layer.entries()){
      const x=left+col*(column+gap),obs=g.nodes[i];
      if(i>=n){nodes[i]={x:x+column/2,y:top};continue}
      const el=document.createElement('button');
      const lit=trace?trace.nodes.has(i):i===sel.from||i===sel.to;
      el.className='node'+(lit?' lit':'');
      el.dataset.node=i;
      el.setAttribute('aria-pressed',String(s.focus===String(i)));
      el.style.cssText=`left:${x}px;top:${top}px;width:${column}px;--col:${lane[obs.group].color};opacity:${trace && !lit ? .48 : 1}`;
      el.innerHTML=`<small>${String(i+1).padStart(2,'0')}　${modules[obs.module]}</small><strong>${html(obs.label)}</strong>`;
      root.append(el);
      height=Math.max(height,el.offsetHeight);
      nodes[i]={x:x+column/2,y:top,el};
    }
    for(const i of layer){
      if(nodes[i].el)nodes[i].el.style.height=height+'px';
      nodes[i].bottom=top+height;
    }
    top+=height+52;
  }
  root.style.height=(top-52+18)+'px';
  const lines=[],labels=[];
  for(const [i,e] of g.edges.entries()){
    const a=nodes[e.from],b=nodes[e.to],route=routes[i];
    const active=trace?trace.edges.has(i):i===idx;
    const c=active?'#00685f':relations[e.type]==='action'?'#3468b1':e.type==='可能'?'#b5632b':'#7c90a2';
    const opacity=trace && !active ? .34 : 1;
    const out=g.edges.filter(z=>z.from===e.from),into=g.edges.filter(z=>z.to===e.to);
    const x1=a.x+(out.indexOf(e)-(out.length-1)/2)*22;
    const x2=b.x+(into.indexOf(e)-(into.length-1)/2)*22;
    let path=`M${x1},${a.bottom}`,cx,cy;
    for(let k=1;k<route.length;k++){
      const u=nodes[route[k-1]],v=nodes[route[k]],last=k===route.length-1;
      const left=k===1?x1:u.x,right=last?x2:v.x;
      cx=(left+right)/2;
      cy=(u.bottom+v.y)/2;
      path+=` C${left},${cy+5} ${right},${cy-5} ${right},${v.y-(last?6:0)}`;
      if(!last)path+=` V${v.bottom}`;
    }
    lines.push(`<g opacity="${opacity}"><path fill="none" stroke="${c}" stroke-width="${active?2.7:1.8}" d="${path}" ${e.type==='可能'?'stroke-dasharray="5 4"':''}/><path d="M${x2-4},${b.y-8}h8l-4,8z" fill="${c}"/></g>`);
    labels.push(`<button data-edge="${i}" aria-label="关系 ${i+1} ${html(g.nodes[e.from].label)} ${e.type} ${html(g.nodes[e.to].label)}" aria-pressed="${i===idx}" style="left:${cx}px;top:${cy}px;opacity:${opacity}" class="edge ${relations[e.type]} ${idx===i?'selected':''}">${e.type} ↓</button>`);
  }
  root.insertAdjacentHTML('afterbegin',`<svg aria-hidden="true">${lines.join('')}</svg>`);
  root.insertAdjacentHTML('beforeend',labels.join(''));
  // Dense joins can put two labels at the same point. Preserve both interactions.
  const boxes=[...root.querySelectorAll('.edge')].map(b=>b.getBoundingClientRect());
  if(boxes.some((b,i)=>boxes.slice(0,i).some(p=>
    b.left < p.right+2 && b.right > p.left-2 && b.top < p.bottom && b.bottom > p.top
  )))drawGraph(w,g,idx,trace,true);
}
init();
