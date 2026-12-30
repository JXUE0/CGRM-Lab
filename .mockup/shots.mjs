import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'; import {execFileSync} from 'node:child_process';
const b64=readFileSync('cgrm_engine.wasm').toString('base64'); mkdirSync('out',{recursive:true});
writeFileSync('out/engine.js',`window.CGRM_WASM="${b64}";`);
const page=readFileSync('.mockup/index.html','utf8');
const D=[[.4,1.2],[.5,1.35],[.6,1.47],[.7,1.9],[.8,1.74],[.9,1.86],[1,1.97]];
const states={answer:{},edited:{data:D,logs:{gravedad:[['g*2','19.41 ± 0.28 m/s²',true],['5 + L','no se puede. Cannot add incompatible SI dimensions [1] and [m].',false]]}},theorem:{sheet:'impares'},broken:{sheet:'impares',step:'n**2 + (2*n + 1) == (n + 2)**2'},figure:{sheet:'filtro'},models:{sheet:'modelos'},board:{option:'B'}};
const shot=(url,name,w,h)=>execFileSync('google-chrome',['--headless=new','--no-sandbox','--hide-scrollbars','--allow-file-access-from-files',`--window-size=${w},${h}`,'--virtual-time-budget=8000',`--screenshot=out/${name}.png`,url],{stdio:'inherit'});
for(const theme of ['light','dark']) for(const [k,v] of Object.entries(states)){
  if(theme==='dark'&&!['answer','theorem','board'].includes(k)) continue;
  const f=`${k}-${theme}`; writeFileSync(`out/${f}.html`,page.replace('<html lang="es">',`<html lang="es" data-theme="${theme}">`).replace('<script src="engine.js">',`<script>window.claude={hot:{data:${JSON.stringify(v)}}}</script><script src="engine.js">`));
  const u=x=>'file://'+process.cwd()+'/out/'+x;
  shot(u(f+'.html'),f,1380,860);
  if(theme==='light'){writeFileSync(`out/m-${k}.html`,`<body style="margin:0;background:#888"><iframe src="${f}.html" style="border:0;width:390px;height:1500px"></iframe><iframe src="${f}.html" style="border:0;width:720px;height:1500px;margin-left:20px"></iframe>`);shot(u(`m-${k}.html`),`m-${k}`,1140,1500)}
}
