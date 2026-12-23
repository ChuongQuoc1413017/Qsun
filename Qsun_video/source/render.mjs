// node render.mjs out fps [t1,t2,...]   frames through the DevTools protocol of a private headless Chrome
import {spawn} from 'node:child_process'; import fs from 'node:fs'
const [,, out, fps='30', only]=process.argv, dir=process.cwd(), N=6; fs.mkdirSync(out,{recursive:true})
const prof=fs.mkdtempSync(dir+'/prof-'), ch=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless=new','--remote-debugging-port=0','--user-data-dir='+prof,'--no-first-run','--force-color-profile=srgb','--allow-file-access-from-files','about:blank'],{stdio:['ignore','ignore','pipe']})
const ws=await new Promise(r=>ch.stderr.on('data',d=>{const m=/ws:\/\/\S+/.exec(d);if(m)r(m[0])})), base='http://'+new URL(ws).host
async function page(){ const j=await (await fetch(base+'/json/new?'+encodeURIComponent('file://'+dir+'/index.html'),{method:'PUT'})).json(), s=new WebSocket(j.webSocketDebuggerUrl); await new Promise(r=>s.onopen=r); let id=0; const p={}; s.onmessage=e=>{const m=JSON.parse(e.data); if(p[m.id]) p[m.id](m)}
 const ev=x=>new Promise((r,j)=>{p[++id]=m=>{const q=m.result; q?.exceptionDetails?j(new Error(q.exceptionDetails.exception?.description)):r(q.result.value)}; s.send(JSON.stringify({id,method:'Runtime.evaluate',params:{expression:x,awaitPromise:true,returnByValue:true}}))})
 let T; for(let i=0;i<100&&!T;i++){ await new Promise(r=>setTimeout(r,100)); T=await ev('window.ready') }  // wait for the page
 if(!T) throw new Error('the page did not load'); return {ev,T} }
try { const ps=await Promise.all(Array.from({length:N},page)), T=ps[0].T, ts=only?only.split(',').map(Number):Array.from({length:Math.round(T*fps)},(_,i)=>i/fps); let k=0
 await Promise.all(ps.map(async p=>{ while(k<ts.length){ const i=k++; const b=await p.ev(`seek(${ts[i]}),document.getElementById('c').toDataURL('image/jpeg',.96).slice(23)`); fs.writeFileSync(`${out}/${only?'t'+ts[i]:String(i).padStart(5,'0')}.jpg`,Buffer.from(b,'base64')) } })); console.log(ts.length,'frames',T,'s')
} catch(e){ console.log('ERR',e.message) } finally { ch.kill(); await new Promise(r=>ch.on('exit',r)); await new Promise(r=>setTimeout(r,500)); fs.rmSync(prof,{recursive:true,force:true,maxRetries:5}) }
