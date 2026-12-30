// Runs inside the mockup page and reports what a reader would see broken.
addEventListener('load',()=>setTimeout(async()=>{
  await document.fonts.ready; const out=[], W=innerWidth, de=document.documentElement;
  const id=e=>e.tagName.toLowerCase()+(e.id?'#'+e.id:'')+(e.className&&e.className.baseVal===undefined&&e.className?'.'+String(e.className).trim().replace(/\s+/g,'.'):'');
  const vis=e=>{for(let x=e;x&&x!==document;x=x.parentElement){const s=getComputedStyle(x);if(s.display==='none'||s.visibility==='hidden'||+s.opacity===0||x.hidden)return false}return true};
  const scroller=e=>{for(let x=e.parentElement;x;x=x.parentElement){const s=getComputedStyle(x);if(/auto|scroll|hidden/.test(s.overflowX)&&x!==document.body&&x!==de)return x}return null};
  if(de.scrollWidth>W) out.push(`PAGE WIDER THAN SCREEN ${de.scrollWidth}>${W}`);
  const px=c=>{const m=c.match(/[\d.]+/g)||[];return m.map(Number)};
  const lum=([r,g,b])=>{const f=v=>{v/=255;return v<=.03928?v/12.92:((v+.055)/1.055)**2.4};return .2126*f(r)+.7152*f(g)+.0722*f(b)};
  const bg=e=>{for(let x=e;x;x=x.parentElement){const c=px(getComputedStyle(x).backgroundColor);if(c.length<4||c[3]>.9)if(c.length)return c}return [255,255,255]};
  const leaves=[]; const tw=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
  while(tw.nextNode()){const n=tw.currentNode,e=n.parentElement;if(!n.data.trim()||/SCRIPT|STYLE|OPTION|TITLE/i.test(e.tagName)||!vis(e))continue;
    const r=document.createRange();r.selectNodeContents(n);const sc=scroller(e);
    for(const b of r.getClientRects()){if(b.width<1)continue;
      let c={l:b.left,t:b.top+b.height*.2,r:b.right,b:b.bottom-b.height*.2};
      if(sc){const s=sc.getBoundingClientRect();if(b.right<s.left||b.left>s.right||b.bottom<s.top||b.top>s.bottom)continue}
      else if(b.right>W+1||b.left<-1)out.push(`OFF SCREEN ${id(e)} "${n.data.trim().slice(0,40)}" ${b.left|0}-${b.right|0}`);
      leaves.push({e,n,...c})}
    if(e.closest('svg')) continue; const s=getComputedStyle(e),a=px(s.color),q=bg(e),x=lum(a),y=lum(q),k=(Math.max(x,y)+.05)/(Math.min(x,y)+.05);
    if(k<(parseFloat(s.fontSize)>=24?3:4.5)) out.push(`CONTRAST ${k.toFixed(2)} ${id(e)} "${n.data.trim().slice(0,30)}" ${s.color}`);
    if(parseFloat(s.fontSize)<12) out.push(`SMALL ${s.fontSize} ${id(e)} "${n.data.trim().slice(0,30)}"`)}
  for(let i=0;i<leaves.length;i++)for(let j=i+1;j<leaves.length;j++){const a=leaves[i],b=leaves[j];if(a.n===b.n)continue;
    const ox=Math.min(a.r,b.r)-Math.max(a.l,b.l),oy=Math.min(a.b,b.b)-Math.max(a.t,b.t);
    if(ox>2&&oy>2&&!(getComputedStyle(a.e).position==='fixed'||a.e.closest('.bar,footer')!==b.e.closest('.bar,footer')))out.push(`OVERLAP "${a.n.data.trim().slice(0,25)}" ${id(a.e)} / "${b.n.data.trim().slice(0,25)}" ${id(b.e)} at ${Math.max(a.l,b.l)|0},${Math.max(a.t,b.t)|0}`)}
  for(const e of document.querySelectorAll('button,input,a,select,textarea,summary'))if(vis(e)){const b=e.getBoundingClientRect();if(b.width&&b.height<(W<500?32:24)&&e.type!=='range')out.push(`SMALL TARGET ${b.width|0}x${b.height|0} ${id(e)} "${(e.innerText||e.value||'').slice(0,20)}"`);
    if(e.tagName==='INPUT'&&e.scrollWidth>e.clientWidth+1)out.push(`CUT INPUT ${id(e)} "${e.value.slice(0,40)}" ${e.scrollWidth}>${e.clientWidth}`)}
  out.push('FONTS '+[...document.fonts].filter(f=>f.status==='loaded').map(f=>f.family+' '+f.weight).join(', '));
  const box=(e,d)=>{const b=e.getBoundingClientRect();if(!b.width||d>4||!vis(e))return;out.push('BOX '+'  '.repeat(d)+`${id(e)} ${b.left|0},${b.top|0} ${b.width|0}x${b.height|0}`+(e.children.length?'':` "${e.textContent.trim().slice(0,30)}"`));if(e.tagName!=='svg')for(const c of e.children)box(c,d+1)};
  for(const c of document.body.children)box(c,0);
  parent.postMessage([...new Set(out)].join('\n'),'*');
},2500));
addEventListener('error',e=>parent.postMessage('ERROR '+e.message,'*'));
