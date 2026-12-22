"use strict";

let study, loadingStudy=false, picked;
function showWeight(){
  const w=Number($("weight").value);
  $("denseShare").textContent=(100-w)+"% MiniLM";
  $("keywordShare").textContent=w+"% BM25";
  $("weight").setAttribute("aria-valuetext",w+" percent keyword, "+(100-w)+" percent semantic");
}
function refreshSearch(){
  showWeight();
  if(lastQuery)liveSearch(lastQuery);
}
$("weight").oninput=showWeight;
$("weight").onchange=refreshSearch;
$("enableRank").onchange=refreshSearch;
$("resetWeight").onclick=()=>{
  $("weight").value=50;
  $("enableRank").checked=false;
  refreshSearch();
};
showWeight();

function useMix(pct,row){
  $("weight").value=pct;
  $("enableRank").checked=true;
  showWeight();
  labelRow=row||null;
  $("input").value=row?.query||"Sleep and memory";
  location.hash="search";
  liveSearch($("input").value);
}
function chooseMix(pct){
  picked=pct;
  for(const b of $("curve").querySelectorAll("button")){
    b.setAttribute("aria-pressed",Number(b.dataset.pct)===pct);
  }
  $("mixResult").innerHTML="<b>"+pct+"% BM25 · "+(100-pct)+"% MiniLM</b><span>"+study.grid[pct].toFixed(4)+" nDCG</span>";
}
$("applyMix").onclick=()=>useMix(picked);
$("curve").onclick=e=>{
  const b=e.target.closest("button");
  if(b)chooseMix(Number(b.dataset.pct));
};

function chart(){
  const {summary:s,keyword_pct:w,grid,tune_count:t,validation_count:n}=study;
  $("labIntro").textContent="We selected a mix on "+t+" queries and compared methods on another "+n+". Queries sharing a relevant paper stayed together.";
  $("labCount").textContent=n+" validation queries";
  const titles={bm25:"BM25",dense:"MiniLM",fusion:"50/50 fusion",weighted:w+"/"+(100-w)+" fusion",rerank:"Reranked"};
  const slowest=Math.max(...Object.values(s).map(x=>x.p95));
  $("benchChart").innerHTML='<div class="benchRow muted"><span>Method</span><span>nDCG@10 ↑</span><span>p95 latency ↓</span></div>'+
    Object.entries(titles).map(([key,title])=>{
      const m=s[key];
      return `<div class="benchRow ${key}"><b><i class="dot"></i>${title}</b>
        <div><strong>${m.ndcg.toFixed(4)}</strong><div class="track"><i style="width:${m.ndcg*100}%"></i></div></div>
        <div><strong>${m.p95.toFixed(2)} ms</strong><div class="track"><i style="width:${m.p95/slowest*100}%"></i></div></div></div>`;
    }).join("");
  $("decision").textContent="Rescoring the top 10 changed nDCG@10 by "+signed(study.rerank_effect.delta)+
    " and p95 latency by "+(s.rerank.p95-s.weighted.p95).toFixed(1)+" ms compared with "+titles.weighted+".";
  $("tuningCaption").textContent="Tuning nDCG@10 by BM25 share. Select any point to try its mix. The highest score used "+w+"% BM25.";
  const pts=Object.entries(grid);
  const low=Math.floor(Math.min(...Object.values(grid))*100)/100-.01;
  const high=Math.ceil(Math.max(...Object.values(grid))*100)/100+.01;
  const y=v=>100*(high-v)/(high-low);
  const points=pts.map(([x,v])=>x+","+y(v)).join(" ");
  $("curve").innerHTML=`<span class="ceiling">${high.toFixed(2)}</span><span class="floor">${low.toFixed(2)}</span>
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      <polygon points="0,100 ${points} 100,100" fill="#e9f6ef"/>
      <polyline points="${points}" stroke="#158368" vector-effect="non-scaling-stroke" stroke-width="2.5" fill="none"/>
    </svg>`+pts.map(([x,v])=>`<button data-pct="${x}" aria-label="${x}% keyword weight, nDCG ${v.toFixed(4)}" style="left:${x}%;top:${y(v)}%"><i></i></button><small style="left:${x}%">${x}</small>`).join("");
  chooseMix(w);
}
function effects(){
  $("effectSummary").innerHTML=[["Weighted fusion vs 50/50",study.weight_effect],["Reranking vs weighted fusion",study.rerank_effect]].map(([label,d])=>
    `<div><b>${label}</b><div class="strip">${["wins","ties","losses"].map((k,i)=>`<i class="${["win","tie","loss"][i]}" style="flex:${d[k]}"></i>`).join("")}</div>
    <span class="up">${d.wins} improved</span> · ${d.ties} unchanged · <span class="down">${d.losses} regressed</span>
    <p>Mean Δ ${signed(d.delta)} · 95% interval ${d.interval.map(signed).join(" to ")}</p></div>`).join("");
  const uncertain=[study.weight_effect,study.rerank_effect].every(d=>d.interval[0]<=0&&d.interval[1]>=0);
  $("intervalNote").textContent=(uncertain?"Both intervals include zero. This sample leaves the average gains uncertain. ":"")+
    "These are internal development results. The official test split remains unused.";
  const change=r=>r.scores.rerank.ndcg-r.scores.weighted.ndcg;
  const rows=study.rows.filter(r=>run.rows.some(item=>item.id===r.id && item.query.length<=512));
  const sample=[rows.find(r=>change(r)>.4)||rows.find(r=>change(r)>0),
                rows.find(r=>change(r)<-.4)||rows.find(r=>change(r)<0)].filter(Boolean);
  $("exampleRows").innerHTML=sample.map(r=>{
    const item=run.rows.find(x=>x.id===r.id);
    return `<button data-example="${item.id}"><b class="${color(change(r))}">#${item.id} · ${signed(change(r))}</b><span>${esc(item.query)}</span><strong>Replay →</strong></button>`;
  }).join("");
}
$("exampleRows").onclick=e=>{
  const id=e.target.closest("button")?.dataset.example;
  if(id)useMix(study.keyword_pct,run.rows.find(x=>x.id===id));
};
window.loadStudy=async function(){
  if(study||loadingStudy)return;
  loadingStudy=true;
  try{
    study=await api("experiment");
    chart();
    effects();
    $("labBody").hidden=false;
  }catch(error){
    study=null;
    $("labIntro").textContent="No matching experiment is available. Run python -m bench.experiment and restart the server.";
  }finally{loadingStudy=false}
};
if(location.hash==="#lab"&&run)window.loadStudy();
