"use strict";
// Same response contract as the local FastAPI backend. No query is sent over HTTP.
window.browserBench = (()=>{
  const files = new Map();
  const pending = new Map();
  let worker, serial = 0;
  function data(name){
    if(!files.has(name))files.set(name,fetch("./"+name+".json").then(r=>{
      if(!r.ok)throw Error("Could not load "+name+". Please reload.");
      return r.json();
    }).catch(err=>{files.delete(name);throw err}));
    return files.get(name);
  }
  function search(body){
    if(!/[\p{L}\p{N}]/u.test(body.query))throw Error("Enter a word or number to search.");
    if(!worker){
      worker=new Worker("./static/worker.js");
      worker.onmessage=({data})=>{
        const task=pending.get(data.id);
        if(!task)return;
        pending.delete(data.id);
        if(data.error)task.reject(Error(data.error));
        else task.resolve(data.results);
      };
      worker.onerror=()=>{
        for(const task of pending.values())task.reject(Error("Unable to load browser search. Please reload in a current browser."));
        pending.clear();
        worker.terminate();
        worker=null;
      };
    }
    return new Promise((resolve,reject)=>{
      const id=++serial;
      pending.set(id,{resolve,reject});
      worker.postMessage({id,body});
    });
  }
  return async (path,options)=>{
    if(path==="search")return search(JSON.parse(options.body));
    if(path==="runs/dev")return data("report");
    if(path==="experiment")return data("experiment");
    const key=path.split("/").pop();
    if(path.startsWith("runs/dev/")){
      const [ranks,titles]=await Promise.all([data("ranks"),data("titles")]);
      return Object.fromEntries(Object.entries(ranks[key]).map(([method,pairs])=>
        [method,pairs.map(([id,score])=>({id,title:titles[id],score}))]));
    }
    if(path.startsWith("documents/")){
      const [id,title,text]=(await data("corpus")).find(row=>row[0]===key);
      return {id,title,text};
    }
    throw Error("Unknown demo request");
  };
})();
