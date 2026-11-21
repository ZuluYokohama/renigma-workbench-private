"use strict";
(function(){
const $=id=>document.getElementById(id);
const TYPE_LABEL={stream:"Streams",channel:"Channels",relation:"Relations (links between readings)",proportion:"Changing proportions",
 events:"Event sets",timing:"Timing links between events",stretch:"Guide stretches",variability:"Variability (channel × scale)",
 level:"Higher levels",change:"Changes / shifts"};
const TYPE_COLOR={stream:"#1f4e9c",channel:"#3d8bfd",relation:"#e0662b",proportion:"#c2185b",events:"#2e9d5b",timing:"#7cb342",
 stretch:"#8e6bbf",variability:"#00897b",level:"#5d6b82",change:"#d32f2f",joint:"#3d8bfd"};
const ORDER=["stream","channel","relation","proportion","events","timing","stretch","change","level","variability"];
let R=null,byId={},cy=null,sel=null,win=0,timer=null,jointIndex=null;
const fmt=v=>v===null||v===undefined?"—":(typeof v==="number"?(Math.abs(v)>=1e4||(v!==0&&Math.abs(v)<1e-3)?v.toExponential(3):+v.toPrecision(5)):Array.isArray(v)?"["+v.map(fmt).join(", ")+"]":String(v));
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const unit=()=>R.position.unit||"";

function nearest(ts,t){ if(!ts||!ts.length) return -1; let lo=0,hi=ts.length-1;
  while(hi-lo>1){const m=(lo+hi)>>1; if(ts[m]<t) lo=m; else hi=m;} return Math.abs(ts[lo]-t)<=Math.abs(ts[hi]-t)?lo:hi;}
function curWin(){return R.windows[win]||null}
function presentIn(e,w){ if(!w||!e.spans||!e.spans.length) return null;
  const sp=e.spans.filter(s=>!s.unit||s.unit===unit()); if(!sp.length) return null;
  return sp.some(s=>s.from!==null&&s.to!==null&&s.from<=w.to&&s.to>=w.from);}
function valueAt(e,w){ if(!w) return null;
  const s=e.series.mismatch_per_window||e.series.proportion||(e.type==="variability"?e.series.variability:null);
  if(!s||!s.t) return null; const i=nearest(s.t,w.mid); if(i<0||Math.abs(s.t[i]-w.mid)>(w.to-w.from)) return null; return s.v[i];}

function loadRun(i){
  R=RUNS[i]; byId={}; R.elements.forEach(e=>byId[e.id]=e); sel=null; win=0;
  const lab=R.label||"run "+(i+1);
  $("banner").innerHTML=/synthetic/i.test(lab)?'<span class="syn">SYNTHETIC EXAMPLE DATA</span>':'<span class="real">'+esc(lab)+'</span>';
  $("scrub").max=Math.max(0,R.windows.length-1); $("scrub").value=0;
  buildJointIndex(); renderList(); renderGraph(); updateWindow(); $("detail").innerHTML='<div class="muted pad">Click any item to see its involvement.</div>';
}
function buildJointIndex(){ jointIndex=null; const J=R.joints,L=R.joint_links; if(!J||!L) return;
  const n=J.t.length, adj=Array.from({length:n},()=>[]);
  for(let k=0;k<L.u.length;k++){adj[L.u[k]].push(k);adj[L.v[k]].push(k);} jointIndex={adj};}

function renderList(){
  const q=$("search").value.trim().toLowerCase(), box=$("list"); box.innerHTML="";
  ORDER.forEach(t=>{ const items=R.elements.filter(e=>e.type===t&&(!q||e.name.toLowerCase().includes(q)||e.id.toLowerCase().includes(q)));
    if(!items.length) return; const h=document.createElement("h4"); const coll=(t==="variability"&&!q);
    h.textContent=(coll?"▸ ":"▾ ")+(TYPE_LABEL[t]||t)+" ("+items.length+")"; box.appendChild(h);
    const wrap=document.createElement("div"); if(coll) wrap.style.display="none";
    h.onclick=()=>{const o=wrap.style.display==="none"; wrap.style.display=o?"":"none"; h.textContent=(o?"▾ ":"▸ ")+h.textContent.slice(2);};
    items.forEach(e=>{const d=document.createElement("div"); d.className="it"+(sel===e.id?" sel":""); d.textContent=e.name; d.title=e.id;
      d.onclick=()=>select(e.id); wrap.appendChild(d);}); box.appendChild(wrap);});
}

function legend(types){ $("legend").innerHTML=types.map(t=>'<i style="background:'+TYPE_COLOR[t]+'"></i>'+esc((TYPE_LABEL[t]||t).split(" (")[0])).join("");}

function renderGraph(){
  const view=$("view").value; if(cy){cy.destroy();cy=null;}
  let nodes=[],edges=[],layout={name:"cose",animate:false,randomize:false,nodeRepulsion:()=>450000,idealEdgeLength:()=>85,edgeElasticity:()=>120,nodeOverlap:30,gravity:0.3,numIter:2500,componentSpacing:80,padding:30};
  const add=(e)=>nodes.push({data:{id:e.id,label:e.name,type:e.type}});
  if(view==="overview"){
    const T=new Set(["stream","channel","relation","proportion","events","timing","stretch","change"]);
    const COL={stream:0,channel:1,relation:2,proportion:2,events:2,timing:3,stretch:3,change:4};
    const cols=[[],[],[],[],[]]; R.elements.filter(e=>T.has(e.type)).forEach(e=>cols[COL[e.type]].push(e));
    const ypos={};
    cols.forEach((c,ci)=>{ if(ci>0){ c.forEach(e=>{const ys=Object.keys(e.links).filter(b=>b in ypos).map(b=>ypos[b]); e._bc=ys.length?ys.reduce((a,b)=>a+b,0)/ys.length:1e9;});
        c.sort((a,b)=>a._bc-b._bc||a.type.localeCompare(b.type)); }
      const gap=Math.max(34,Math.min(90,620/Math.max(1,c.length)));
      c.forEach((e,k)=>{ ypos[e.id]=(k-(c.length-1)/2)*gap; nodes.push({data:{id:e.id,label:e.name,type:e.type},position:{x:ci*250,y:ypos[e.id]}});});});
    layout={name:"preset",fit:true,padding:30};
    legend([...T]); $("legend").innerHTML+="<br>columns: streams → channels → relations, proportions, event sets → timing links, guide stretches → changes. Faded dashed = missing in the current window; relation size = its mismatch in the window; red ring = change inside the window.";
  } else if(view==="variability"){
    const vs=R.elements.filter(e=>e.type==="variability"); const rows={};
    vs.forEach(e=>{const k=e.facts.stream+" · "+e.facts["channel part"]; (rows[k]=rows[k]||[]).push(e);});
    const rk=Object.keys(rows).sort(), scales=[...new Set(vs.map(e=>e.facts["scale (readings)"]))].sort((a,b)=>a-b);
    const multi=new Set(vs.map(e=>e.facts.stream)).size>1;
    vs.forEach(e=>nodes.push({data:{id:e.id,label:(multi?e.facts.stream+" ":"")+e.facts["channel part"]+" @"+e.facts["scale (readings)"],type:"variability"},
      position:{x:120*scales.indexOf(e.facts["scale (readings)"]),y:70*rk.indexOf(e.facts.stream+" · "+e.facts["channel part"])}}));
    layout={name:"preset"}; $("legend").innerHTML="left → right: finer → coarser scale · rows: channel parts · colour: variability in the current window (darker = more) · links: how scales move together";
  } else if(view==="levels"){
    const ls=R.elements.filter(e=>e.type==="level"); const grp={};
    ls.forEach(e=>{const g=e.id.split("/")[0]; (grp[g]=grp[g]||[]).push(e);});
    Object.keys(grp).forEach((g,gi)=>grp[g].forEach((e,k)=>nodes.push({data:{id:e.id,label:e.name+"\n"+fmt(e.facts.items)+" items · "+fmt(e.facts.connections)+" connections",type:"level"},position:{x:260*gi,y:110*k}})));
    layout={name:"preset"}; $("legend").innerHTML="Each level is built from the connections of the level below. Click level 0 or 1 to open the points view.";
  } else if(view==="points"){ renderPoints(); return; }
  const ids=new Set(nodes.map(n=>n.data.id)), seen=new Set();
  nodes.forEach(n=>{const e=byId[n.data.id]; Object.entries(e.links).forEach(([b,why])=>{ if(!ids.has(b)) return;
    const k=[n.data.id,b].sort().join("|"); if(seen.has(k)) return; seen.add(k);
    edges.push({data:{id:"e"+seen.size,source:n.data.id,target:b,label:why}});});});
  cy=cytoscape({container:$("graph"),elements:{nodes,edges},layout,wheelSensitivity:0.25,style:[
    {selector:"node",style:{"background-color":el=>TYPE_COLOR[el.data("type")]||"#888",label:"data(label)","font-size":10,"text-wrap":"ellipsis","text-max-width":200,
      color:"#223","text-valign":"center","text-halign":"right","text-margin-x":6,width:16,height:16}},
    {selector:"node[type='stream']",style:{width:26,height:26,shape:"round-rectangle"}},
    {selector:"node[type='relation'],node[type='proportion']",style:{shape:"diamond"}},
    {selector:"node[type='change']",style:{shape:"triangle",width:12,height:12}},
    {selector:"node[type='variability']",style:{"text-valign":"bottom","text-halign":"center","text-margin-x":0,"text-margin-y":3,"font-size":9}},
    {selector:"node[type='level']",style:{"text-valign":"bottom","text-halign":"center","text-margin-x":0,"text-margin-y":4,"text-wrap":"wrap"}},
    {selector:"node[type='level']",style:{shape:"round-rectangle",width:30,height:22}},
    {selector:"edge",style:{width:1,"line-color":"#c3cad6","curve-style":"unbundled-bezier","control-point-distances":[0]}},
    {selector:".dim",style:{opacity:0.3}},{selector:".absent",style:{"background-opacity":0.15,"border-width":1,"border-style":"dashed","border-color":"#999"}},
    {selector:".hot",style:{"border-width":3,"border-color":"#d32f2f"}},
    {selector:".selected",style:{"border-width":4,"border-color":"#111","z-index":10}},
    {selector:".nb",style:{"line-color":"#1557c0",width:2.5}}]});
  cy.on("tap","node",ev=>{const id=ev.target.id(); if(id.startsWith("level:")&&/\/(0|1)$/.test(id)){ $("view").value="points"; renderGraph(); updateWindow(); } select(id);});
  if(sel) highlight();
}

function renderPoints(){
  const J=R.joints,L=R.joint_links,w=curWin();
  if(!J||!L){ $("graph").innerHTML='<div class="pad muted">No point-level links in this run.</div>'; return; }
  const CAP=450; let idx=[]; const okU=k=>!J.unit||!J.unit[k]||J.unit[k]===unit();
  for(let i=0;i<J.t.length;i++) if(okU(J.stream[i])&&(!w||(J.t[i]>=w.from&&J.t[i]<=w.to))) idx.push(i);
  let note=""; if(idx.length>CAP){const s=idx.length/CAP; idx=idx.filter((_,k)=>Math.floor(k%s)===0).slice(0,CAP); note=" · showing "+idx.length+" of the points in this window";}
  const inS=new Set(idx), lanes=J.streams, mm=L.mismatch.filter(v=>v!==null&&v>0), mmax=mm.length?Math.max(...mm):1;
  const t0=w?w.from:Math.min(...J.t), t1=w?w.to:Math.max(...J.t), sx=900/Math.max(1e-9,t1-t0);
  const nodes=idx.map(i=>({data:{id:"j"+i,label:"",type:"joint",wt:J.weight[i]},position:{x:(J.t[i]-t0)*sx,y:60*J.stream[i]}}));
  const lanesUsed=[...new Set(idx.map(i=>J.stream[i]))];
  lanesUsed.forEach(k=>nodes.push({data:{id:"lane"+k,label:lanes[k],type:"lane"},position:{x:-90,y:60*k},selectable:false}));
  const edges=[]; for(let k=0;k<L.u.length;k++) if(inS.has(L.u[k])&&inS.has(L.v[k]))
    edges.push({data:{id:"l"+k,source:"j"+L.u[k],target:"j"+L.v[k],m:L.mismatch[k]===null?0:Math.min(1,L.mismatch[k]/mmax)}});
  cy=cytoscape({container:$("graph"),elements:{nodes,edges},layout:{name:"preset"},wheelSensitivity:0.25,style:[
    {selector:"node[type='joint']",style:{width:7,height:7,"background-color":"#3d8bfd","background-opacity":el=>{const v=el.data("wt");return v===null?0.15:0.25+0.75*v;}}},
    {selector:"node[type='lane']",style:{"background-opacity":0,label:"data(label)","font-size":10,color:"#334"}},
    {selector:"edge",style:{width:1.5,"curve-style":"bezier","line-color":el=>`rgb(${Math.round(80+175*el.data("m"))},${Math.round(150-110*el.data("m"))},${Math.round(200-170*el.data("m"))})`}},
    {selector:".selected",style:{"border-width":3,"border-color":"#111",width:12,height:12}},{selector:".nb",style:{width:4}}]});
  $("legend").innerHTML="Points in the current window (left → right in "+esc(unit()||"position")+"; one row per stream piece). Point shade = trust weight; link colour blue → red = small → large mismatch"+note+". Click a point or a link.";
  cy.on("tap","node[type='joint']",ev=>showJoint(+ev.target.id().slice(1)));
  cy.on("tap","edge",ev=>showJointLink(+ev.target.id().slice(1)));
}

function select(id){ sel=id; const e=byId[id]; if(!e) return; renderList();
  if(cy&&!cy.getElementById(id).length){ const v=e.type==="variability"?"variability":e.type==="level"?"levels":"overview";
    if($("view").value!==v){ $("view").value=v; renderGraph(); }}
  highlight(); showDetail(e);}
function highlight(){ if(!cy) return; cy.elements().removeClass("selected nb dim"); const n=cy.getElementById(sel); if(!n.length) return;
  const nb=n.closedNeighborhood(); cy.elements().not(nb).addClass("dim"); n.addClass("selected"); n.connectedEdges().addClass("nb");}

function chip(id,why){const e=byId[id]; return '<span class="chip" data-id="'+esc(id)+'">'+esc(e?e.name:id)+(why?' <small>'+esc(why)+'</small>':'')+'</span>';}
function bindChips(root){root.querySelectorAll(".chip[data-id]").forEach(c=>c.onclick=()=>select(c.dataset.id));
  root.querySelectorAll("[data-t]").forEach(c=>c.onclick=()=>gotoTime(+c.dataset.t));}
function gotoTime(t){ if(!R.windows.length) return; const i=nearest(R.windows.map(w=>w.mid),t); setWin(i);}

function factsTable(f){return "<table>"+Object.entries(f).filter(([k,v])=>v!==null&&v!==undefined).map(([k,v])=>"<tr><td>"+esc(k)+"</td><td>"+esc(fmt(v))+"</td></tr>").join("")+"</table>";}
function showDetail(e){
  const d=$("detail"); let h="<h3>"+esc(e.name)+"</h3><div class='type'>"+esc((TYPE_LABEL[e.type]||e.type).split(" (")[0])+" · "+esc(e.id)+"</div>"+factsTable(e.facts);
  const groups={}; Object.entries(e.links).forEach(([b,why])=>(groups[why]=groups[why]||[]).push(b));
  if(Object.keys(groups).length){ h+="<h5>Takes part in / connected to</h5>";
    Object.entries(groups).forEach(([why,ids])=>{ h+="<div class='chips'><span class='muted' style='width:100%'>"+esc(why)+" ("+ids.length+")</span>"+ids.slice(0,60).map(b=>chip(b)).join("")+(ids.length>60?" <span class='muted'>+"+(ids.length-60)+" more</span>":"")+"</div>";});}
  if(e.spans&&e.spans.length){ h+="<h5>Present (gaps between these are missing readings, not zeros)</h5><div class='changes'>"+
    e.spans.slice(0,40).map(s=>"<div"+(!s.unit||s.unit===unit()?" data-t='"+s.from+"'":"")+">"+fmt(s.from)+" → "+fmt(s.to)+" "+esc(s.unit||unit())+(s.on?" (guide position)":"")+"</div>").join("")+"</div>";}
  const plots=[];
  if(e.series.weight){h+="<h5>Trust weight over time</h5><div class='plot' id='p_w'></div>"; plots.push("w");}
  if(e.series.mismatch_per_window){h+="<h5>Mismatch per window (how much this relation disagrees with the data)</h5><div class='plot' id='p_m'></div>"; plots.push("m");}
  if(e.series.proportion){h+="<h5>Proportion per window</h5><div class='plot' id='p_p'></div>"; plots.push("p");}
  if(e.series.times){h+="<h5>When the events happen</h5><div class='plot' id='p_t'></div>"; plots.push("t");}
  if(e.type==="variability"&&e.series.variability){h+="<h5>Variability at this scale over time</h5><div class='plot' id='p_v1'></div>"; plots.push("v1");}
  if(Array.isArray(e.series.variability)){ e.series.variability.forEach((vv,k)=>{h+="<h5>Variability by scale · "+esc(vv.part)+" (rows: scale in readings; colour: variability, log)</h5><div class='plot' id='p_vh"+k+"'></div>"; plots.push("vh"+k);});}
  if(e.series.weight&&e.series.weight.thinned||e.series.times&&e.series.times.thinned) h+="<div class='note'>Long series are thinned for display only; the saved results are complete.</div>";
  const ch=(e.changes||[]).slice().sort((a,b)=>a.t-b.t);
  if(ch.length){h+="<h5>Changes it touches (click to jump)</h5><div class='changes'>"+ch.map(c=>"<div data-t='"+c.t+"'>"+fmt(c.t)+" "+esc(unit())+" · "+esc(c.what)+(c.size!==undefined&&c.size!==null?" <span class='muted'>(size "+fmt(c.size)+")</span>":"")+"</div>").join("")+"</div>";}
  if(e.type==="change"&&e.facts.at!==null) h+="<div class='chips' style='margin-top:6px'><span class='chip' data-t='"+e.facts.at+"'>jump to this moment</span></div>";
  d.innerHTML=h; bindChips(d);
  const base={margin:{l:44,r:8,t:6,b:28},xaxis:{title:{text:unit(),font:{size:10}},tickfont:{size:9}},yaxis:{tickfont:{size:9}},showlegend:false,shapes:[]};
  const cfg={displaylogo:false,responsive:true,modeBarButtonsToRemove:["toImage","lasso2d","select2d"]};
  const absent=()=>{ if(!e.spans||!e.spans.length||!e.series.weight) return []; const t=e.series.weight.t, sh=[], lo=t[0], hi=t[t.length-1];
    let prev=lo; e.spans.filter(s=>!s.on).forEach(s=>{ if(s.from>prev) sh.push({type:"rect",xref:"x",yref:"paper",x0:prev,x1:s.from,y0:0,y1:1,fillcolor:"#999",opacity:0.18,line:{width:0}}); prev=s.to;});
    if(prev<hi) sh.push({type:"rect",xref:"x",yref:"paper",x0:prev,x1:hi,y0:0,y1:1,fillcolor:"#999",opacity:0.18,line:{width:0}}); return sh;};
  const marks=()=>ch.map(c=>({type:"line",xref:"x",yref:"paper",x0:c.t,x1:c.t,y0:0,y1:1,line:{color:c.what==="starts"?"#2e7d32":c.what==="stops"?"#6d4c41":"#d32f2f",width:1,dash:"dot"}}));
  plots.forEach(p=>{ const div="p_"+p, L=JSON.parse(JSON.stringify(base)); let data=[];
    if(p==="w"){data=[{x:e.series.weight.t,y:e.series.weight.v,mode:"lines",line:{width:1,color:"#1f4e9c"},connectgaps:false}]; L.shapes=absent().concat(marks()); L.yaxis.range=[0,1.05];}
    if(p==="m"){const s=e.series.mismatch_per_window; data=[{x:s.t,y:s.v,type:"bar",marker:{color:"#e0662b"}}]; L.shapes=marks();}
    if(p==="p"){const s=e.series.proportion; data=[{x:s.t,y:s.v,mode:"lines+markers",marker:{size:3},line:{color:"#c2185b"}}]; L.shapes=marks();}
    if(p==="t"){data=[{x:e.series.times.t,y:e.series.times.t.map(()=>0),mode:"markers",marker:{symbol:"line-ns-open",size:12,color:"#2e9d5b"}}]; L.yaxis.visible=false;}
    if(p==="v1"){const s=e.series.variability; data=[{x:s.t,y:s.v,mode:"lines",line:{color:"#00897b"},connectgaps:false}]; L.yaxis.type="log";}
    if(p.startsWith("vh")){const s=e.series.variability[+p.slice(2)]; const z=s.scales.map((_,j)=>s.v.map(row=>row[j]===null||row[j]<=0?null:Math.log10(row[j])));
      data=[{x:s.t,y:s.scales.map(String),z,type:"heatmap",colorscale:"Viridis",showscale:false,hoverongaps:false}]; L.yaxis.type="category"; L.shapes=marks();}
    L.shapes.push(winShape()); Plotly.newPlot(div,data,L,cfg);});
}
function winShape(){const w=curWin(); return w?{type:"rect",xref:"x",yref:"paper",x0:w.from,x1:w.to,y0:0,y1:1,fillcolor:"#1557c0",opacity:0.12,line:{width:0},name:"win"}:{};}

function showJoint(i){ const J=R.joints,L=R.joint_links; sel=null; if(cy){cy.elements().removeClass("selected nb"); const n=cy.getElementById("j"+i); n.addClass("selected"); n.connectedEdges().addClass("nb");}
  const ks=jointIndex?jointIndex.adj[i]:[]; const raw=J.raw[J.stream[i]];
  let h="<h3>Point "+i+"</h3><div class='type'>Level 0 · one reading of the stream piece "+esc(J.streams[J.stream[i]])+"</div>"+factsTable({"stream":raw,"stream piece":J.streams[J.stream[i]],"reading number":J.row[i],"at":J.t[i],"trust weight":J.weight[i],"position unit":J.unit?J.unit[J.stream[i]]:null,"links it takes part in":ks.length});
  h+="<div class='chips'>"+chip("stream:"+raw)+"</div><h5>Its links (Level 1)</h5><div class='changes'>"+ks.map(k=>{const o=L.u[k]===i?L.v[k]:L.u[k];
    return "<div data-link='"+k+"'>→ point "+o+" ("+esc(J.streams[J.stream[o]])+", at "+fmt(J.t[o])+") · "+esc(byId["link:"+L.piece[k]]?byId["link:"+L.piece[k]].name:"piece "+L.piece[k])+" · mismatch "+fmt(L.mismatch[k])+"</div>";}).join("")+"</div>";
  const pcs=[...new Set(ks.map(k=>L.piece[k]))]; if(pcs.length) h+="<h5>Relations it is part of</h5><div class='chips'>"+pcs.map(p=>chip("link:"+p)).join("")+"</div>";
  $("detail").innerHTML=h; bindChips($("detail")); $("detail").querySelectorAll("[data-link]").forEach(d=>d.onclick=()=>showJointLink(+d.dataset.link));}
function showJointLink(k){ const J=R.joints,L=R.joint_links,u=L.u[k],v=L.v[k];
  if(cy){cy.elements().removeClass("selected nb"); cy.getElementById("l"+k).addClass("nb");}
  let h="<h3>Link "+k+"</h3><div class='type'>Level 1 · a link between two readings</div>"+factsTable({"from point":u+" ("+J.streams[J.stream[u]]+" @ "+fmt(J.t[u])+")","to point":v+" ("+J.streams[J.stream[v]]+" @ "+fmt(J.t[v])+")",
    "spacing":Math.abs(J.t[v]-J.t[u]),"mismatch":L.mismatch[k],"trust weight":L.weight?L.weight[k]:null});
  h+="<div class='chips'>"+chip("link:"+L.piece[k],"relation it belongs to")+"</div><div class='chips' style='margin-top:6px'><span class='chip' data-j='"+u+"'>open point "+u+"</span><span class='chip' data-j='"+v+"'>open point "+v+"</span></div>";
  $("detail").innerHTML=h; bindChips($("detail")); $("detail").querySelectorAll("[data-j]").forEach(d=>d.onclick=()=>showJoint(+d.dataset.j));}

function updateWindow(){
  const w=curWin(); $("wlabel").textContent=w?("window "+(win+1)+"/"+R.windows.length+" · "+fmt(w.from)+" → "+fmt(w.to)+" "+unit()):"no windows in this run";
  document.querySelectorAll("#detail .plot").forEach(p=>{ if(!p.layout) return; const sh=(p.layout.shapes||[]).filter(s=>s.name!=="win"); sh.push(winShape()); Plotly.relayout(p,{shapes:sh});});
  if(!cy||!$("follow").checked) return; const view=$("view").value;
  if(view==="points"){ renderPoints(); return; }
  if(view==="overview"){ let vals=[]; cy.nodes().forEach(n=>{const e=byId[n.id()]; if(!e) return; n.removeClass("absent hot");
      const p=presentIn(e,w); if(p===false) n.addClass("absent");
      if(e.type==="change"&&w&&e.facts.at>=w.from&&e.facts.at<=w.to) n.addClass("hot");
      const v=valueAt(e,w); if(e.type==="relation"&&v!==null) vals.push([n,v]);});
    const mx=Math.max(1e-12,...vals.map(x=>x[1])); vals.forEach(([n,v])=>n.style({width:12+22*v/mx,height:12+22*v/mx}));}
  if(view==="variability"){ const vals=[]; cy.nodes().forEach(n=>{const e=byId[n.id()]; const v=valueAt(e,w); vals.push([n,v]);});
    const lv=vals.filter(x=>x[1]>0).map(x=>Math.log10(x[1])), lo=Math.min(...lv), hi=Math.max(...lv);
    vals.forEach(([n,v])=>{ if(!(v>0)){n.style({"background-color":"#ddd"});return;} const f=hi>lo?(Math.log10(v)-lo)/(hi-lo):0.5;
      n.style({"background-color":`rgb(${Math.round(220-200*f)},${Math.round(240-130*f)},${Math.round(235-110*f)})`});});}
}
function setWin(i){ win=Math.max(0,Math.min(R.windows.length-1,i)); $("scrub").value=win; updateWindow();}

RUNS.forEach((r,i)=>{const o=document.createElement("option"); o.value=i; o.textContent=r.label||("run "+(i+1)); $("run").appendChild(o);});
$("run").onchange=()=>loadRun(+$("run").value);
$("view").onchange=()=>{renderGraph(); updateWindow();};
$("search").oninput=renderList;
$("scrub").oninput=()=>setWin(+$("scrub").value);
$("play").onclick=()=>{ if(timer){clearInterval(timer);timer=null;$("play").textContent="▶";return;} $("play").textContent="❚❚";
  timer=setInterval(()=>{ if(win>=R.windows.length-1) setWin(0); else setWin(win+1);},450);};
document.addEventListener("keydown",ev=>{ if(ev.target.tagName==="INPUT"&&ev.target.type!=="range") return;
  if(ev.key==="ArrowRight") setWin(win+1); if(ev.key==="ArrowLeft") setWin(win-1);});
window.__viewer={select,setWin,loadRun,get R(){return R}};
if(RUNS.length) loadRun(0);
})();
