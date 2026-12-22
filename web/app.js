"use strict";
const $ = id => document.getElementById(id);
const paths = {
  chart:"M4 20V10h3v10zm7 0V4h3v16zm7 0V8h3v12z",
  flask:"M9 3h6m-5 0v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8",
  book:"M12 5Q6 2 2 5V20Q6 17 12 20Q18 17 22 20V5Q18 2 12 5V20",
  database:"M4 6a8 3 0 1 1 16 0a8 3 0 1 1-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0",
  moon:"M20 15a9 9 0 0 1-11-11A9 9 0 1 0 20 15Z",
  sun:"M12 7a5 5 0 1 0 0 10a5 5 0 1 0 0-10M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
  rise:"M3 17l6-6 4 4 8-9m-7 0h7v7",
  fall:"M3 7l6 6 4-4 8 9m-7 0h7v-7",
  bm25:"M4 5h16M4 12h12M4 19h8",
  dense:"M5 7l14 10M5 17 19 7M5 7v10M19 7v10M5 4v0m14 16v0",
  fusion:"M3 7l9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4",
  info:'M12 3a9 9 0 1 1 0 18a9 9 0 1 1 0 -18M12 11v5M12 8h.01',
  search:'M10 3a7 7 0 1 1 0 14a7 7 0 1 1 0 -14M15 15l6 6',
  download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  right:'M9 6l6 6-6 6', left:'M15 6l-6 6 6 6', close:'M6 6l12 12M18 6 6 18'
};
const icon = name => `<svg width="17" height="17" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML=icon(el.dataset.icon));
const names = {bm25:"BM25",dense:"MiniLM",fusion:"Fusion"};
const methods = Object.keys(names);
const fmt = x => x.toFixed(3);
const signed = x => (x>0?"+":"")+fmt(x);
const color = x => x>0?"up":x<0?"down":"";
const esc = value => String(value).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const delta = r => r.metrics.fusion.ndcg-r.metrics.bm25.ndcg;
const category = r => delta(r)>0?"win":delta(r)<0?"loss":"tie";
const pageSize = 10;
let run, page=0, tab="all", descending=true, filtered=[], detailVersion=0;
const tabs = {all:"All",win:"Improved",loss:"Regressed",tie:"Unchanged"};

async function api(path,options){
  if(window.browserBench)return window.browserBench(path,options);
  const response = await fetch("/v1/"+path,options);
  if(!response.ok){
    if(response.status===422) throw Error("Enter a valid query with at least one letter or number.");
    throw Error("Request failed ("+response.status+"). Try again.");
  }
  return response.json();
}
function theme(dark){
  document.documentElement.dataset.theme=dark?"dark":"light";
  $("theme").innerHTML=icon(dark?"sun":"moon");
  $("theme").title="Switch to "+(dark?"light":"dark")+" mode";
  $("theme").setAttribute("aria-label",$("theme").title);
}
try{theme(localStorage.getItem("bench-theme")==="dark")}catch{theme(false)}
$("theme").onclick=()=>{
  theme(document.documentElement.dataset.theme!=="dark");
  try{localStorage.setItem("bench-theme",document.documentElement.dataset.theme)}catch{}
};
const help={
  ndcg:"How close to the top are the relevant papers? Higher is better.",
  recall:"What share of relevant papers appeared in the first five? Higher is better.",
  p95:"95% of searches finished within this time. Lower is better."
};
function showMeasure(metric){
  const s=run.summary,latency=metric==="p95";
  const best=methods.reduce((a,b)=>(latency?s[a][metric]<=s[b][metric]:s[a][metric]>=s[b][metric])?a:b);
  const ceiling=latency?Math.max(...methods.map(m=>s[m].p95)):1;
  const unit=x=>latency?x.toFixed(2)+" ms":fmt(x);
  const desc={bm25:"Keywords",dense:"Meaning",fusion:"Both"};
  $("measureHelp").textContent=help[metric];
  for(const button of $("measures").children)button.setAttribute("aria-pressed",button.dataset.measure===metric);
  $("summary").innerHTML=methods.map(m=>`<div class="scoreLine ${m}">
    <div class="identifier"><span>${icon(m)}</span><div>${names[m]}<small>${desc[m]}</small></div></div>
    <div class="track"><i style="width:${s[m][metric]*100/ceiling}%"></i></div>
    <b>${unit(s[m][metric])}</b></div>`).join("");
  const metricName=latency?"p95 latency":metric==="ndcg"?"nDCG@10":"Recall@5";
  $("conclusion").innerHTML=icon("chart")+"<span><strong>"+names[best]+"</strong> "+(latency?"has the lowest ":"has the highest ")+metricName+" at <strong>"+unit(s[best][metric])+"</strong>.</span>";
}
$("measures").onclick=e=>{if(e.target.dataset.measure)showMeasure(e.target.dataset.measure)};
function overview(){
  const {meta,summary,intervals,rows}=run;
  $("caption").textContent=meta.documents.toLocaleString("en-US")+" abstracts   ·   "+meta.queries+" queries   ·   3 retrieval methods";
  showMeasure("ndcg");
  const counts={all:rows.length,win:0,tie:0,loss:0};
  rows.forEach(r=>counts[category(r)]++);
  const gain=summary.fusion.ndcg-summary.bm25.ndcg;
  const groups=["win","tie","loss"];
  let cursor=0;
  const arcs=groups.map(key=>{
    const length=100*counts[key]/rows.length;
    const arc=`<circle cx="80" cy="80" r="68" pathLength="100" class="${key}" fill="none" stroke-width="17" stroke-dasharray="${Math.max(0,length-.75)} 100" stroke-dashoffset="${-cursor}" />`;
    cursor+=length;
    return arc;
  });
  $("impact").innerHTML=`<div class="impactGrid">
    <div class="ring"><svg viewBox="0 0 160 160" aria-hidden="true">${arcs.join("")}</svg>
    <div><strong>${counts.all}</strong><small>queries</small></div></div>
    <div class="keys">${groups.map(g=>`<button data-filter="${g}" class="legend ${g}" title="Show ${tabs[g].toLowerCase()} queries"><i class="dot"></i><span>${tabs[g]}</span><b>${counts[g]}</b><small>${(100*counts[g]/rows.length).toFixed(1)}%</small></button>`).join("")}</div>
    </div><div id="change"><b class="${color(gain)}">${signed(gain)}</b> nDCG@10 <span>95% CI &nbsp; ${intervals.fusion.map(signed).join(" to ")}</span></div>`;
  $("tabs").innerHTML=Object.entries(tabs).map(([key,label])=>`<button data-key="${key}" class="${key}">${key==="all"?"":'<i class="dot"></i>'}${label}<small>${counts[key]}</small></button>`).join("");
  renderRows();
}
$("impact").onclick=e=>{
  const key=e.target.closest("[data-filter]")?.dataset.filter;
  if(!key)return;
  $("filter").value="";
  document.querySelector('[data-key="'+key+'"]').click();
  document.querySelector(".queries").scrollIntoView({block:"start"});
};
document.addEventListener("keydown",e=>{
  if(e.key==="/"&&!e.ctrlKey&&!e.metaKey&&!$("overview").hidden&&!document.querySelector("dialog[open]")&&e.target.tagName!=="INPUT"){
    e.preventDefault();$("filter").focus();
  }
});
function renderRows(){
  const term=$("filter").value.trim().toLowerCase();
  filtered=run.rows.filter(r=>(tab==="all"||category(r)===tab)&&
    (r.query.toLowerCase().includes(term)||("#"+r.id).includes(term)));
  filtered.sort((a,b)=>(descending?-1:1)*(delta(a)-delta(b))||Number(a.id)-Number(b.id));
  for(const button of $("tabs").children){
    button.classList.toggle("selected",button.dataset.key===tab);
    button.setAttribute("aria-pressed",button.dataset.key===tab);
  }
  $("sort").lastElementChild.textContent=descending?"↓":"↑";
  $("total").textContent=filtered.length;
  const start=page*pageSize;
  const shown=filtered.slice(start,start+pageSize);
  $("rows").innerHTML=shown.map(r=>`<tr data-id="${r.id}"><td><button><span>#${r.id}</span><strong>${esc(r.query)}</strong></button></td>
    ${methods.map(m=>"<td>"+fmt(r.metrics[m].ndcg)+"</td>").join("")}
    <td><span class="delta ${color(delta(r))}">${signed(delta(r))}</span></td><td>${icon("right")}</td></tr>`).join("")||
    '<tr><td colspan="6">No matching queries. Try a shorter phrase or another filter.</td></tr>';
  $("range").textContent=filtered.length?`${start+1}–${start+shown.length} of ${filtered.length} queries`:"0 queries";
  $("pages").textContent=(filtered.length?page+1:0)+" / "+Math.ceil(filtered.length/pageSize);
  $("prev").disabled=!page;
  $("next").disabled=start+pageSize>=filtered.length;
}
$("filter").oninput=()=>{page=0;renderRows()};
$("sort").onclick=()=>{descending=!descending;page=0;renderRows()};
$("tabs").onclick=e=>{
  const key=e.target.closest("button")?.dataset.key;
  if(key){tab=key;descending=key!=="loss";page=0;renderRows()}
};
$("prev").onclick=()=>{page--;renderRows()};
$("next").onclick=()=>{page++;renderRows()};
function columns(hits,labels,caption){
  const visible=hits.rerank?[...methods,"rerank"]:methods;
  const label=m=>m==="rerank"?"Reranked":names[m];
  const picker=visible.map((m,i)=>`<button data-list="${m}" aria-pressed="${i===0}">${label(m)}</button>`).join("");
  return `<div class="switch methodPicker">${picker}</div><div class="columns ${hits.rerank?"four":""}">`+visible.map((m,i)=>
    `<section class="column ${m} ${i===0?"chosen":""}"><div class="method"><i class="dot"></i>${label(m)}<small>${caption(m)}</small></div>`+
    (hits[m].map((doc,i)=>{
      const good=labels.includes(doc.id);
      return `<button class="hit ${good?"relevant":""}" data-doc="${doc.id}"><b>${i+1}</b>
        <span>${esc(doc.title)}<small>${good?"Relevant · ":""}#${doc.id} · score ${doc.score.toFixed(4)}</small>
        ${doc.previous?`<small class="move ${color(doc.previous-i-1)}">Fusion rank ${doc.previous} → ${i+1}</small>`:""}</span></button>`;
    }).join("")||'<p>No matching terms.</p>')+"</section>").join("")+"</div>";
}
function tracePaper(e){
  const columns=e.target.closest(".columns");
  if(!columns)return;
  const hit=e.target.closest(".hit");
  const leaving=e.type==="pointerout"||e.type==="focusout";
  if(leaving&&hit?.contains(e.relatedTarget))return;
  for(const el of columns.querySelectorAll(".hit")){
    el.classList.toggle("matched",!!hit&&!leaving&&hit.dataset.doc===el.dataset.doc);
  }
}
for(const event of ["pointerover","pointerout","focusin","focusout"])document.addEventListener(event,tracePaper);
document.addEventListener("click",e=>{
  const button=e.target.closest("button[data-list]");
  if(!button)return;
  const picker=button.parentElement;
  for(const item of picker.children)item.setAttribute("aria-pressed",item===button);
  for(const el of picker.nextElementSibling.children)el.classList.toggle("chosen",el.classList.contains(button.dataset.list));
});
function openDialog(title,content,narrow=false){
  const d=$("detail");
  d.classList.toggle("narrow",narrow);
  $("title").textContent=title;
  $("inside").innerHTML=content;
  d.showModal();
  d.scrollTop=0;
  return ++detailVersion;
}
$("rows").onclick=e=>openQuery(e.target.closest("tr")?.dataset.id);
document.querySelector(".examples").onclick=e=>openQuery(e.target.closest("button")?.dataset.case);
async function openQuery(id){
  if(!id)return;
  const row=run.rows.find(r=>r.id===id);
  const version=openDialog("Query #"+id,"<p>Loading rankings…</p>");
  try{
    const hits=await api("runs/dev/"+id);
    if(version!==detailVersion)return;
    const places=methods.map(m=>hits[m].findIndex(item=>row.labels.includes(item.id))+1);
    const ranks=methods.map((m,i)=>`<div class="${m}"><i class="dot"></i> ${names[m]} <strong>${places[i]?"#"+places[i]:"Outside top 10"}</strong></div>`);
    $("inside").innerHTML=`<p>${esc(row.query)}</p><p>First relevant result in each list</p>
      <div class="rankSummary">${ranks.join("")}</div>
      <p>Marked relevant in SciFact &nbsp; ${row.labels.map(x=>`<button class="up" data-doc="${x}">#${x}</button>`).join(", ")}. Open a result to read its abstract.</p>`+
      columns(hits,row.labels,m=>"nDCG "+fmt(row.metrics[m].ndcg));
  }catch(err){$("inside").textContent=err.message}
};
document.addEventListener("click",async e=>{
  const doc=e.target.closest("[data-doc]")?.dataset.doc;
  if(!doc)return;
  $("abstract").textContent="Loading abstract…";
  $("paper").showModal();
  $("paper").scrollTop=0;
  try{
    const item=await api("documents/"+doc);
    $("abstract").innerHTML=`<h3>${esc(item.title)}</h3><small>SciFact · Document #${doc}</small><p>${esc(item.text)}</p>`;
  }catch(err){$("abstract").textContent=err.message}
});
for(const dialog of document.querySelectorAll("dialog")){
  dialog.querySelector(".close").onclick=()=>dialog.close();
  dialog.onclick=e=>{if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close()}};
}
$("info").onclick=$("metrics").onclick=()=>{
  if(!run)return;
  const m=run.meta;
  openDialog("Methodology",`
    <h3>Development data</h3><p>All ${m.queries} judged train queries from <a target="_blank" rel="noopener" href="https://github.com/beir-cellar/beir/wiki/Datasets-available">BEIR SciFact ↗</a> against ${m.documents} title–abstract pairs. No fitting or official test evaluation. Claims are benchmark inputs, not verified findings. Unjudged results count as zero gain.</p>
    <h3>Retrieval</h3><p>BM25 scores matching terms (k₁ = ${m.k1}, b = ${m.b}). MiniLM uses the first 256 tokens including special tokens, an 8-bit ONNX encoder and exact cosine search. Fusion adds 1 / (${m.rrf_k} + rank) for each appearance in the top ${m.depth} of either list. Raw scores use different scales.</p>
    <h3>Quality</h3><p>nDCG@10 rewards relevant documents near the top. Recall@5 measures the fraction of known relevant documents found among the first five. Both are macro averages. Δ on Benchmark is Fusion minus BM25 on nDCG@10. The 95% interval uses 2,000 paired query bootstrap samples with seed 42.</p>
    <h3>Experiments</h3><p>The original Benchmark stays fixed at 50/50. In Live search, each list’s points are scaled by twice its share. With reranking enabled, a MiniLM cross-encoder scores each of the top ten query–paper pairs, then sorts by that score. It cannot recover a missing candidate.</p><p>Queries sharing any relevant paper stay in one group. Three quarters of groups tune the mix. The rest compare methods. We resample validation groups 2,000 times to estimate uncertainty. The original development set was explored earlier, so this is an internal check.</p>
    <h3>Runtime</h3><p>p95 is the 95th percentile of in-process retrieval time after ten warm-ups. Fusion includes both retrieval stages. Local CPU, four ONNX threads, sequential queries. Network and page rendering excluded.</p>
    <p>Built ${esc(new Date(m.utc).toLocaleString())} · ${esc(m.platform)} · Python ${esc(m.python)}<br>Index ${m.index.slice(0,16)} · Model ${m.model.slice(0,12)}</p>`,true);
};
$("download").onclick=()=>{
  const fields=["id","query","relevant_ids",...methods.flatMap(m=>["ndcg10","recall5","mrr10","ms"].map(k=>m+"_"+k)),"fusion_delta_ndcg10"];
  const csv=filtered.map(r=>[r.id,r.query,r.labels.join(" "),...methods.flatMap(m=>{
    const s=r.metrics[m];return [s.ndcg,s.recall,s.rr,s.ms];
  }),delta(r)]);
  const quote=v=>{
    let s=String(v);
    if(typeof v==="string"&&/^[=+@-]/.test(s))s="'"+s;
    return '"'+s.replaceAll('"','""')+'"';
  };
  const blob=new Blob([[fields,...csv].map(row=>row.map(quote).join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"});
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);a.download="scifact-dev-"+tab+".csv";a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
function route(){
  const live=location.hash==="#search";
  const lab=location.hash==="#lab";
  $("lab").hidden=!lab;
  $("search").hidden=!live;
  $("overview").hidden=live||lab||!run;
  $("overviewTab").classList.toggle("active",!live&&!lab);
  $("labTab").classList.toggle("active",lab);
  $("searchTab").classList.toggle("active",live);
  if(live){
    if(!lastQuery&&!$("input").value){
      $("input").value=examples[0];
      liveSearch(examples[0]);
    }
    if(!matchMedia("(max-width:680px)").matches)$("input").select();
  }
  if(lab&&run)window.loadStudy?.();
}
window.onhashchange=route;
const examples=["Sleep and memory","Air pollution and cognition","Exercise and blood pressure"];
$("suggestions").innerHTML=examples.map(s=>"<button>"+s+"</button>").join("");
$("suggestions").onclick=e=>{
  if(e.target.tagName==="BUTTON"){
    $("input").value=e.target.textContent;
    $("searchForm").requestSubmit();
  }
};
let searchId=0, lastQuery="", labelRow=null;
async function liveSearch(query){
  const id=++searchId;
  lastQuery=query;
  const keyword_pct=Number($("weight").value),rerank=$("enableRank").checked;
  if(labelRow?.query!==query)labelRow=null;
  $("live").textContent=window.browserBench?"Running locally in your browser. The first search loads the model and index…":"Searching…";
  try{
    const data=await api("search",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({query,k:rerank?10:5,keyword_pct,rerank})});
    if(searchId!==id)return;
    const note=labelRow?"Green marks known relevant papers for #"+labelRow.id+".":"Select a title to read its abstract.";
    $("live").innerHTML="<p>Results for <b>"+esc(query)+"</b>. "+note+"</p>"+
      columns(data.hits,labelRow?.labels||[],m=>data.ms[m].toFixed(2)+" ms");
  }catch(err){if(searchId===id)$("live").textContent=err.message}
}
$("searchForm").onsubmit=e=>{e.preventDefault();liveSearch($("input").value.trim())};
api("runs/dev").then(data=>{
  run=data;
  overview();
  $("status").hidden=true;
  route();
}).catch(err=>{$("status").textContent="Could not load the run. "+err.message});
