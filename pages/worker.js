"use strict";
importScripts("./ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./", self.location.href).href;
const sessions = new Map();
let ready, docs, vectors, vocab, lengths, avg, index;
const terms = value => value.toLowerCase().replaceAll("ß","ss").match(/[\p{L}\p{N}]+/gu)||[];

async function getAsset(name, method="json"){
  const response=await fetch("../"+name);
  if(!response.ok)throw Error("Cannot load "+name);
  return response[method]();
}
function model(name){
  if(!sessions.has(name)){
    sessions.set(name,ort.InferenceSession.create(new URL("../"+name,self.location.href).href,
      {executionProviders:["wasm"]}).catch(err=>{sessions.delete(name);throw err}));
  }
  return sessions.get(name);
}
async function prepare(){
  const [rows,buffer,tokenizer]=await Promise.all([
    getAsset("corpus.json"),getAsset("vectors.bin","arrayBuffer"),
    getAsset("tokenizer.json"),model("model.onnx")
  ]);
  docs=rows;
  vectors=new Float32Array(buffer);
  if(vectors.length!==docs.length*384)throw Error("Index size mismatch");
  vocab=new Map(Object.entries(tokenizer.model.vocab));
  index=new Map();
  lengths=docs.map(([,title,body],i)=>{
    const words=terms(title+" "+body);
    const counts=new Map();
    for(const word of words)counts.set(word,(counts.get(word)||0)+1);
    for(const [key,tf] of counts){
      if(!index.has(key))index.set(key,[]);
      index.get(key).push(i,tf);
    }
    return words.length;
  });
  avg=lengths.reduce((a,b)=>a+b,0)/lengths.length;
}
function lexical(query){
  const scores=new Float64Array(docs.length);
  for(const term of new Set(terms(query))){
    const postings=index.get(term);
    if(!postings)continue;
    const df=postings.length/2,idf=Math.log1p((docs.length-df+.5)/(df+.5));
    for(let j=0;j<postings.length;j+=2){
      const doc=postings[j],freq=postings[j+1];
      scores[doc]+=idf*freq*2.5/(freq+1.5*(.25+.75*lengths[doc]/avg));
    }
  }
  return top(scores,true);
}
function top(scores,positiveOnly=false){
  const order=Array.from(scores.keys()).filter(i=>!positiveOnly||scores[i]>0);
  return order.sort((a,b)=>scores[b]-scores[a]).slice(0,100).map(i=>({
    id:docs[i][0],title:docs[i][1],score:scores[i],index:i
  }));
}
function tokens(text,limit){
  const pieces=[];
  const words=text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu,"")
    .replace(/[\p{P}!-/:-@\[-\x60{-~\u4e00-\u9fff]/gu," $& ").split(/\s+/u);
  for(const word of words){
    if(!word)continue;
    let start=0,sub=[];
    if(word.length>100)sub=[100];
    else while(start<word.length){
      let stop=word.length;
      for(;stop>start;stop--){
        const token=(start?"##":"")+word.slice(start,stop);
        if(vocab.has(token)){sub.push(vocab.get(token));break}
      }
      if(start===stop){sub=[100];break}
      start=stop;
    }
    pieces.push(...sub);
    if(pieces.length>=limit)break;
  }
  return pieces.slice(0,limit);
}
async function infer(session,rows,split){
  const width=Math.max(...rows.map(row=>row.length));
  const dims=[rows.length,width];
  const tensor=fn=>new ort.Tensor("int64",BigInt64Array.from(
    rows.flatMap(row=>Array.from({length:width},(_,j)=>BigInt(fn(row,j))))),dims);
  const feed={
    input_ids:tensor((row,j)=>row[j]||0),
    attention_mask:tensor((row,j)=>Number(j<row.length)),
    token_type_ids:tensor((row,j)=>Number(j>=split&&j<row.length))
  };
  const output=await session.run(feed);
  return output[session.outputNames[0]].data;
}
async function semantic(query){
  const ids=[101,...tokens(query,254),102];
  const hidden=await infer(await model("model.onnx"),[ids],ids.length);
  const vector=new Float32Array(384);
  for(let i=0;i<hidden.length;i++)vector[i%384]+=hidden[i];
  const norm=Math.hypot(...vector)||1;
  for(let j=0;j<384;j++)vector[j]/=norm;
  const scores=new Float32Array(docs.length);
  for(let i=0;i<docs.length;i++){
    let dot=0;
    for(let j=0;j<384;j++)dot+=vectors[384*i+j]*vector[j];
    scores[i]=dot;
  }
  return top(scores);
}
function blend(a,b,pct){
  const table=new Map();
  for(const [ranking,weight] of [[a,pct/50],[b,(100-pct)/50]]){
    if(!weight)continue;
    ranking.forEach((doc,i)=>{
      if(!table.has(doc.id))table.set(doc.id,{...doc,score:0});
      table.get(doc.id).score+=weight/(61+i);
    });
  }
  return Array.from(table.values()).sort((x,y)=>y.score-x.score||(x.id<y.id?-1:1));
}
async function rerank(query,shortlist){
  if(!shortlist.length)return [];
  const prefix=[101,...tokens(query,64),102];
  const rows=shortlist.map(doc=>[...prefix,...tokens(doc.title+" "+docs[doc.index][2],255-prefix.length),102]);
  const logits=await infer(await model("reranker.onnx"),rows,prefix.length);
  return shortlist.map((doc,i)=>({...doc,previous:i+1,score:logits[i]})).sort((a,b)=>b.score-a.score);
}
async function search(body){
  if(!ready)ready=prepare().catch(err=>{ready=null;throw err});
  await ready;
  if(body.rerank)await model("reranker.onnx");
  const start=performance.now();
  const bm25=lexical(body.query),mid=performance.now();
  const dense=await semantic(body.query),after=performance.now();
  const fusion=blend(bm25,dense,body.keyword_pct);
  const ms={bm25:mid-start,dense:after-mid,fusion:performance.now()-start};
  const hits={bm25,dense,fusion};
  if(body.rerank){
    hits.rerank=await rerank(body.query,fusion.slice(0,10));
    ms.rerank=performance.now()-start;
  }
  for(const name in hits)hits[name]=hits[name].slice(0,body.k);
  return {hits,ms};
}
let queue=Promise.resolve();
self.onmessage=({data:{id,body}})=>{
  queue=queue.then(async()=>{
    try{self.postMessage({id,results:await search(body)})}
    catch(err){
      console.error(err);
      self.postMessage({id,error:"Could not load browser inference. Check your connection and retry in a current browser with WebAssembly."});
    }
  });
};
