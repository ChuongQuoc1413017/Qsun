// Introduction video of Qsun: seek(t) draws the frame at t seconds. All numbers come from data.js (results of Qsun).
const X = document.getElementById('c').getContext('2d'), W = 1920, H = 1080
const NAVY='#14243D', NIGHT='#0E1A2E', BLUE='#2F6DB5', MID='#4F77A0', PALE='#CCD9E8', GREY='#5B6776', LINE='#C9D1DB', WHITE='#FFFFFF', ORANGE='#E07A10', AMBER='#F0A020', PEACH='#FCE6CC'
const SANS='"Avenir Next", "Helvetica Neue", Arial', MONO='Menlo, monospace'
const S = [0, 7.5, 20, 30, 40, 55, 65, 72.5, 80]          // start of each scene (bars of 2.5 s), end of the video
const cl = (x,a=0,b=1) => Math.min(b,Math.max(a,x)), lerp=(a,b,u)=>a+(b-a)*u
const E = (t,a,d=.7) => 1-Math.pow(1-cl((t-a)/d),3)           // ease out
const IO = (t,a,d) => { const u=cl((t-a)/d); return u*u*(3-2*u) }
function text(s,x,y,size,color,o={}) {
  X.save(); X.globalAlpha*=o.a??1; X.font=`${o.w??500} ${size}px ${o.mono?MONO:SANS}`; X.fillStyle=color; X.textAlign=o.al??'left'; X.textBaseline='alphabetic'
  if (o.ls) X.letterSpacing=o.ls+'px'; X.fillText(s,x,y); const w=X.measureText(s).width; X.restore(); return w }
const rise=(s,x,y,size,color,t,a,o={})=>{ const u=E(t,a,.8); if(u>0) text(s,x,y+(1-u)*26,size,color,{...o,a:u*(o.a??1)}) }
const line=(x1,y1,x2,y2,c,w=3)=>{X.strokeStyle=c;X.lineWidth=w;X.beginPath();X.moveTo(x1,y1);X.lineTo(x2,y2);X.stroke()}
const disc=(x,y,r,c)=>{X.fillStyle=c;X.beginPath();X.arc(x,y,Math.max(0,r),0,7);X.fill()}
const poly=(pts,c,w)=>{X.strokeStyle=c;X.lineWidth=w;X.lineJoin='round';X.beginPath();pts.forEach((p,i)=>i?X.lineTo(...p):X.moveTo(...p));X.stroke()}
const bg=c=>{X.fillStyle=c;X.fillRect(0,0,W,H)}
const fade=(a,f)=>{ if(a<=0) return; X.save(); X.globalAlpha*=a; f(); X.restore() }

// the logo of docs/_static/logo.svg, drawn in time u: 0..1
function logo(cx,cy,size,u) {
  const k=size/64; X.save(); X.translate(cx,cy); X.scale(k,k); X.lineCap='round'
  disc(0,0,4.5*E(u,0,.2),AMBER)
  const r=IO(u,.12,.42); X.strokeStyle=ORANGE; X.lineWidth=6
  if(r>0){ X.lineCap='butt'; X.beginPath(); X.arc(0,0,15.5,Math.PI/4,Math.PI/4+2*Math.PI*r); X.stroke(); X.lineCap='round' }
  const q=E(u,.5,.2); if(q>0) line(4,4,4+17*q,4+17*q,ORANGE,6)
  for(let i=1;i<8;i++){ const v=E(u,.55+.04*i,.17); if(v<=0) continue
    const a=Math.PI/4*(i+1), d=i%2; const r0=d?23:23, r1=d?29:29                  // clockwise from the tail
    line(r0*Math.cos(a),r0*Math.sin(a),lerp(r0,r1,v)*Math.cos(a),lerp(r0,r1,v)*Math.sin(a),AMBER,4) }
  X.restore() }

// 1. title
function title(t) { bg(NIGHT)
  const g=X.createRadialGradient(960,400,40,960,400,900); g.addColorStop(0,`rgba(240,160,32,${.20*E(t,.8,3)})`); g.addColorStop(1,'rgba(240,160,32,0)'); X.fillStyle=g; X.fillRect(0,0,W,H)
  logo(960,370,340,cl(t/2.6))
  rise('Qsun',960,730,170,WHITE,t,2.0,{al:'center',w:700})
  rise('A quantum computer you can run in Python',960,830,50,'#D5DEEA',t,2.9,{al:'center'}) }

// 2. circuit
const CODE=[['from Qsun.Qcircuit import Qubit',.7],['from Qsun.Qgates import H, CNOT',1.2],['from Qsun.Qmeas import measure_all',1.7],['',0],
 ['circuit = Qubit(3)',2.6],['H(circuit, 0)',3.5],['CNOT(circuit, 0, 1)',4.4],['CNOT(circuit, 1, 2)',5.4],['',0],['measure_all(circuit, 1000)',6.8]]
function codeLine(s,x,y,size) { const re=/(from|import)\b|([A-Za-z_]+)(?=\()|(\d+)|[^\w]+|\w+/g; let m,cx=x
  while((m=re.exec(s))) cx+=text(m[0],cx,y,size,m[1]?BLUE:m[2]?'#B85F08':m[3]?'#1E7F6B':NAVY,{mono:1,w:400}); return cx }
function gate(x,y,s,r,c,u) { if(u<=0) return; X.save(); X.translate(x,y); X.scale(u,u); X.fillStyle=c; X.fillRect(-r,-r,2*r,2*r); text(s,0,r*.36,r*1.05,WHITE,{al:'center',w:600}); X.restore() }
function cnot(x,y1,y2,u,c,k=1) { if(u<=0) return; line(x,y1,x,lerp(y1,y2,u),c,5*k); disc(x,y1,12*k*u,c); if(u>.6){ const v=(u-.6)/.4; X.strokeStyle=c; X.lineWidth=5*k
    X.fillStyle=WHITE; X.beginPath(); X.arc(x,y2,25*k*v,0,7); X.fill(); X.stroke(); line(x-25*k*v,y2,x+25*k*v,y2,c,5*k); line(x,y2-25*k*v,x,y2+25*k*v,c,5*k) } }
function circuit(t) { bg(WHITE)
  rise('Write a circuit in a few lines',120,170,76,NAVY,t,.1,{w:700})
  let caret=null
  CODE.forEach(([s,a],i)=>{ if(!s||t<a) return; const y=300+i*62, n=Math.floor((t-a)*52); const x=codeLine(s.slice(0,n),120,y,33); caret=[x,y] })
  if(caret&&(t%1<.55||t<7.6)) { X.fillStyle=ORANGE; X.fillRect(caret[0]+4,caret[1]-29,4,38) }
  const x0=1120,x1=1800,ys=[330,440,550]
  ys.forEach((y,i)=>{ const u=E(t,2.95+.12*i,.9); if(u>0){ line(x0,y,lerp(x0,x1,u),y,LINE,4); text('0',x0-34,y+13,38,GREY,{al:'center',a:u}) } })
  gate(1240,ys[0],'H',36,ORANGE,E(t,3.8,.5)); cnot(1400,ys[0],ys[1],E(t,4.85,.7),NAVY); cnot(1560,ys[1],ys[2],E(t,5.85,.7),NAVY)
  const m=E(t,7.4,.5); ys.forEach(y=>{ if(m>0){ X.fillStyle=WHITE; X.globalAlpha=m; X.fillRect(1684,y-34,72,68); X.strokeStyle=NAVY; X.lineWidth=4; X.strokeRect(1684,y-34,72,68)
    X.beginPath(); X.arc(1720,y+16,21,Math.PI,0); X.stroke(); line(1720,y+16,1736,y-14,NAVY,4); X.globalAlpha=1 } })
  const h=E(t,7.6,.6); fade(h,()=>{ const by=880; line(x0-30,by,x1,by,LINE,3); const g=IO(t,7.8,2)
    for(let i=0;i<8;i++){ const b=i.toString(2).padStart(3,'0'), n=(D.ghz[b]||0)*g, x=x0+10+i*88; X.fillStyle=ORANGE; X.fillRect(x-24,by-n*.42,48,n*.42)
      text(b,x,by+42,28,D.ghz[b]?NAVY:GREY,{al:'center',w:D.ghz[b]?700:500}); if(D.ghz[b]) text(Math.round(n),x,by-n*.42-14,30,NAVY,{al:'center',w:600}) } })
  rise('Three entangled qubits: all 0 or all 1.',x0-30,985,36,GREY,t,9.4) }

// 3. 300 qubits
function big(t) { bg(NIGHT)
  rise('300 qubits on a laptop',120,170,76,WHITE,t,.1,{w:700})
  const P=i=>{ const r=Math.floor(i/30), c=i%30; return [150+(r%2?29-c:c)*55.9, 268+r*47] }, front=lerp(-1,320,IO(t,.9,3.8))
  for(let i=0;i<300;i++){ const [x,y]=P(i), on=i<=front; if(i&&on){ const p=P(i-1); line(...p,x,y,'#9A5A14',4) } }
  for(let i=0;i<300;i++){ const [x,y]=P(i), a=E(t,.2+i*.0012,.4), on=i<=front, hot=cl(1-(front-i)/14); disc(x,y,(on?9+6*(on?hot:0):7)*a,on?(hot>.05&&front<299?'#FFD58A':AMBER):'#3A4C68') }
  rise('A full state vector needs 2',120,850,44,'#D5DEEA',t,4.3); { const u=E(t,4.3,.8); X.font=`500 44px ${SANS}`; let x=120+X.measureText('A full state vector needs 2').width
    text('300',x+2,850-20+(1-u)*26,28,'#D5DEEA',{a:u}); text('numbers. No computer can store that.',x+64,850+(1-u)*26,44,'#D5DEEA',{a:u}) }
  rise('Qsun picks one of 14 simulators to fit the circuit: solved in 0.03 s.',120,930,44,AMBER,t,5.9,{w:600}) 
  rise('300-qubit GHZ state, matrix product state simulator, 10-core Apple laptop',120,1000,28,'#8FA1B8',t,6.4) }

// 4. compiler: the circuit that Qsun returns
const T1='T1', GATES=[['H',2],['c',1,2],['H',3],['c',1,3],['T',2],['c',0,2],['T',2],['c',1,2],['H',1],['c',0,1],['T',2],['c',0,2],['T',3],['c',0,3],['H',1],['T',3],['c',1,3],['T',3],['c',0,3],['T',2],['R',2],['T',3],['R',3]]
const COL=(()=>{ const f=[0,0,0,0]; return GATES.map(g=>{ const q=g[0]=='c'?[g[1],g[2]]:[g[1]], a=Math.min(...q), b=Math.max(...q); let c=0; for(let k=a;k<=b;k++) c=Math.max(c,f[k]); for(let k=a;k<=b;k++) f[k]=c+1; return c }) })()
function compiler(t) { bg(WHITE)
  rise('A compiler that checks its own work',120,170,76,NAVY,t,.1,{w:700})
  const wires=(x0,x1,y0,a)=>{ for(let i=0;i<4;i++){ const u=E(t,a+.06*i,.8); if(u>0) line(x0,y0+i*74,lerp(x0,x1,u),y0+i*74,LINE,4) } }
  rise('Your circuit',120,280,36,GREY,t,.5,{w:600}); wires(120,560,340,.5)
  const tof=(x,ty,u)=>{ if(u<=0) return; line(x,340,x,lerp(340,ty,u),NAVY,5); disc(x,340,12*u,NAVY); disc(x,414,12*u,NAVY); if(u>.7){ X.fillStyle=WHITE; X.strokeStyle=NAVY; X.lineWidth=5; X.beginPath(); X.arc(x,ty,25,0,7); X.fill(); X.stroke(); line(x-25,ty,x+25,ty,NAVY,5); line(x,ty-25,x,ty+25,NAVY,5) } }
  tof(260,488,E(t,.9,.6)); tof(420,562,E(t,1.2,.6))
  rise('Compiled by Qsun',660,280,36,GREY,t,2.2,{w:600}); wires(660,1800,340,2.2)
  const n=Math.max(...COL)+1, dx=1080/n
  GATES.forEach((g,i)=>{ const u=E(t,2.7+COL[i]*.13,.45), x=660+30+dx*(COL[i]+.5); if(g[0]=='c') cnot(x,340+g[1]*74,340+g[2]*74,u,NAVY,.78); else gate(x,340+g[1]*74,g[0],24,g[0]=='T'?ORANGE:MID,u) })
  // 14 -> 8 T gates
  rise('T gates, the costly ones on error-corrected hardware',120,740,36,GREY,t,1.7,{w:600})
  for(let i=0;i<14;i++){ const u=E(t,1.8+.05*i,.4), off=i>=8?IO(t,5.2+(i-8)*.1,.8):0; if(off<1) fade(1-off,()=>gate(154+i*84,816+off*120,'T',32,ORANGE,u)) }
  const v=IO(t,5.2,1.1); fade(E(t,1.9,.6),()=>{ text(v>0?8+Math.round(6*(1-v)):14,1800,850,150,NAVY,{al:'right',w:700}); fade(v,()=>text('14 →',1670,850,90,'#8A95A3',{al:'right',w:600})) })
  const k=E(t,6.6,.6); if(k>0){ poly([[126,966],[126+16*cl(k*2),966+16*cl(k*2)],...(k>.5?[[142+36*(k*2-1),982-38*(k*2-1)]]:[])],'#1E7F6B',8); rise('Verified equal to the original circuit',200,984,44,NAVY,t,6.6,{w:600}) } }

// 5. applications
const APPS=[['Algorithms','Grover search finds 1 of 32 items in 4 steps'],['Optimization','A variational circuit finds the ground state of a magnet'],['Machine learning','A quantum kernel separates two classes: 99.5% test accuracy'],['Finance','Amplitude estimation prices call options'],['Physics','A quantum particle tunnels through a barrier']]
const BX={x:760,y:290,w:1040,h:560}, AD=2.7, A0=.9
function axes(xl,yl){ line(BX.x,BX.y+BX.h,BX.x+BX.w,BX.y+BX.h,LINE,3); text(xl,BX.x+BX.w,BX.y+BX.h+(xl?46:0),28,GREY,{al:'right'}); if(yl) text(yl,BX.x,BX.y-18,28,GREY) }
const legend=(x,y,c,s,kind)=>{ if(kind=='dot') disc(x+14,y-9,10,c); else line(x-4,y-9,x+32,y-9,c,5); text(s,x+46,y,28,NAVY) }
const PLOT=[
 t=>{ axes('32 items','probability'); const s=cl((t-.35)/1.6)*4, i=Math.min(3,Math.floor(s)), u=IO(s-i,0,1); for(let k=0;k<32;k++){ const p=lerp(D.grover[i][k],D.grover[i+1][k],u), h=p*BX.h*.94; X.fillStyle=k==22?ORANGE:MID; X.fillRect(BX.x+8+k*32.2,BX.y+BX.h-h,24,h) }
   const p=lerp(D.grover[i][22],D.grover[i+1][22],u); text((p>.995?'99.9':(100*p).toFixed(0))+'%',BX.x+8+22*32.2-24,BX.y+BX.h-p*BX.h*.94+34,42,NAVY,{al:'right',w:700}) },
 t=>{ axes('200 optimization steps','energy'); const h=D.vqe.h, lo=-7.6, hi=Math.max(...h)+.2, y=e=>BX.y+BX.h*(1-(e-lo)/(hi-lo)); X.setLineDash([14,10]); line(BX.x,y(D.vqe.E0),BX.x+BX.w,y(D.vqe.E0),NAVY,3); X.setLineDash([])
   const n=Math.max(2,Math.floor(IO(t,.2,1.7)*h.length)); poly(h.slice(0,n).map((e,i)=>[BX.x+i/(h.length-1)*BX.w,y(e)]),ORANGE,7); disc(BX.x+(n-1)/(h.length-1)*BX.w,y(h[n-1]),12,ORANGE); legend(1340,340,ORANGE,'variational circuit'); X.setLineDash([10,7]); legend(1340,390,NAVY,'exact energy'); X.setLineDash([]) },
 t=>{ const s=BX.h/60, x0=BX.x+240, m=.955, r=IO(t,.7,1.1); X.save(); X.beginPath(); X.rect(x0,BX.y,BX.h*r,BX.h); X.clip(); X.fillStyle='#DCE6F2'; X.fillRect(x0,BX.y,BX.h,BX.h); X.translate(x0+BX.h/2,BX.y+BX.h/2); X.scale(m,m); X.translate(-x0-BX.h/2,-BX.y-BX.h/2); D.ml.grid.forEach((v,i)=>{ X.fillStyle=v?PEACH:'#DCE6F2'; X.fillRect(x0+(i%60)*s,BX.y+BX.h-(Math.floor(i/60)+1)*s,s+.6,s+.6) }); X.restore()
   D.ml.X.forEach((p,i)=>{ const u=E(t,.05+i*.003,.3), a=x0+(p[0]*m+1)/2*BX.h, b=BX.y+BX.h*(1-(p[1]*m+1)/2); disc(a,b,10*u,WHITE); disc(a,b,8*u,D.ml.y[i]?ORANGE:BLUE) }) },
 t=>{ axes('','option price'); const f=D.fin, x=k=>BX.x+(k-83)/44*BX.w, y=v=>BX.y+BX.h*(1-v/23), n=Math.max(2,Math.floor(IO(t,.15,1)*f.KK.length)); poly(f.KK.slice(0,n).map((k,i)=>[x(k),y(f.bs[i])]),MID,6); f.K.forEach((k,i)=>disc(x(k),y(f.q[i]),14*E(t,.9+.1*i,.35),ORANGE)); [80,90,100,110,120].forEach(k=>k>83&&text(k,x(k),BX.y+BX.h+46,28,GREY,{al:'center'})); text('strike',BX.x-10,BX.y+BX.h+46,28,GREY)
   legend(1400,340,ORANGE,'Qsun, 16 qubits','dot'); legend(1400,390,MID,'Black–Scholes') },
 t=>{ axes('position','probability density'); const w=D.wave, s=cl((t-.25)/2.4)*(w.f.length-1), i=Math.min(w.f.length-2,Math.floor(s)), u=s-i, x=v=>BX.x+(v+45)/90*BX.w, b=BX.y+BX.h; X.fillStyle=NAVY; X.fillRect(x(-.55),BX.y+60,x(.45)-x(-.55),BX.h-60); text('barrier',x(0),BX.y+40,28,NAVY,{al:'center'})
   const pts=w.x.map((v,j)=>[x(v),b-lerp(w.f[i][j],w.f[i+1][j],u)*BX.h*.8]); X.fillStyle='rgba(224,122,16,.25)'; X.beginPath(); X.moveTo(pts[0][0],b); pts.forEach(p=>X.lineTo(...p)); X.lineTo(pts.at(-1)[0],b); X.fill(); poly(pts,ORANGE,6)
   fade(E(t,2.1,.4),()=>text('55% passes',x(24),BX.y+BX.h*.42,40,NAVY,{al:'center',w:700})) }]
function apps(t) { bg(WHITE)
  rise('Algorithms and applications included',120,170,76,NAVY,t,.1,{w:700})
  const k=cl(Math.floor((t-A0)/AD),0,4)
  APPS.forEach(([n],i)=>{ const u=E(t,.3+.1*i,.7), on=t>=A0?cl(1-Math.abs(cl((t-A0)/AD-.5,0,4)-i)*AD*2+AD-.3+ (i==k?.3:0)):0; const act=i==k&&t>A0-.2; text(n,120+(act?28:0),365+i*108,50,act?NAVY:'#8A95A3',{a:u,w:act?700:500}); if(act){ X.fillStyle=ORANGE; X.fillRect(120,365+i*108-40,8,50) } })
  if(t>A0-.2){ const s=t-A0-k*AD, a=Math.min(cl((s+.1)/.3),k<4?cl((AD-s)/.2):1); fade(a,()=>{ PLOT[k](s); text(APPS[k][1],BX.x,970,36,NAVY,{w:600}) }) } }

// 6. speed: the bars run in real time
function speed(t) { bg(WHITE)
  rise('Up to 100 times faster than Qsun 1.x',120,170,76,NAVY,t,.1,{w:700}); rise('The same 18-qubit circuit, shown in real time',120,250,40,GREY,t,.4)
  const s=Math.max(0,t-1.1), L=1450; [['Qsun 1.x',5.7,MID,430],['Qsun 2.0',.05,ORANGE,640]].forEach(([n,T,c,y],i)=>{ rise(n,120,y,46,NAVY,t,.5+.1*i,{w:600}); const u=cl(s/T); fade(E(t,.6,.5),()=>{ X.fillStyle='#E9EDF2'; X.fillRect(120,y+28,L,66) }); X.fillStyle=c; X.fillRect(120,y+28,L*u,66)
    if(s>0) text(u<1?s.toFixed(1)+' s':T+' s',L+150,y+78,50,u<1?GREY:NAVY,{w:700}) })
  rise('Runs on NumPy alone. Add Numba, an NVIDIA GPU or JAX when you need more.',120,880,40,NAVY,t,3.0,{w:600})
  rise('One layer of H, RY, RZ and CNOT gates on a 10-core Apple laptop',120,950,28,GREY,t,3.4) }

// 7. structure
const LAY=[['Performance','measure and verify',PEACH,NAVY,440],['Applications','solve problems',PALE,NAVY,345],['Tools','simulate and compile',MID,WHITE,247],['Core','build circuits','#1F3A5F',WHITE,149]]
const SUB=['Analysis, verification, data complexity','Algorithms, optimization, learning, finance, physics','Simulators, compiler, noise, encoding, networks','Circuits, gates, measurements, OpenQASM']
function structure(t) { bg(WHITE); const cx=560, by=1010
  for(let i=3;i>=0;i--); LAY.forEach(([n,d,c,ink,r],i)=>{ const u=E(t,.2+(3-i)*.35,.9); if(u<=0) return; disc(cx,by-r*u,r*u+(i?5:0),WHITE); disc(cx,by-r*u,r*u,c); const y=i<3?by-2*r+(2*r-2*LAY[i+1][4])/2-6:by-r-6; fade(cl((u-.6)/.4),()=>{ text(n,cx,y+6,42,ink,{al:'center',w:700}); text(d,cx,y+46,28,ink,{al:'center'}) }) })
  rise('One package, four layers',1090,250,64,NAVY,t,.1,{w:700})
  LAY.forEach(([n,,c],i)=>{ const y=400+i*150, a=1.6+(3-i)*.3-1; rise(n,1090,y,44,NAVY,t,a,{w:700}); rise(SUB[i],1090,y+50,31,GREY,t,a+.1); }) }

// 8. end
function end(t) { bg(NIGHT); const g=X.createRadialGradient(960,300,40,960,300,900); g.addColorStop(0,'rgba(240,160,32,.2)'); g.addColorStop(1,'rgba(240,160,32,0)'); X.fillStyle=g; X.fillRect(0,0,W,H)
  logo(960,250,240,cl(t/1.6)); rise('Qsun is free and open source',960,520,84,WHITE,t,.8,{al:'center',w:700})
  rise('github.com/ChuongQuoc1413017/Qsun',960,650,48,AMBER,t,1.5,{al:'center',w:600}); rise('chuongquoc1413017.github.io/Qsun',960,725,48,AMBER,t,1.7,{al:'center',w:600})
  rise('Q. C. Nguyen, L. B. Ho, L. Nguyen Tran and H. Q. Nguyen,',960,870,30,'#A9B8CB',t,2.4,{al:'center'}); rise('Machine Learning: Science and Technology 3, 015034 (2022)',960,915,30,'#A9B8CB',t,2.5,{al:'center'}) 
  const o=IO(t,6.6,.8); if(o>0){ X.fillStyle=`rgba(14,26,46,${o})`; X.fillRect(0,0,W,H) } }

const SC=[title,circuit,big,compiler,apps,speed,structure,end]
function seek(t) { let i=0; while(i<7&&t>=S[i+1]) i++; X.globalAlpha=1; SC[i](t-S[i])
  const n=i+1, D0=.55; if(n<8&&t>S[n]-D0){ const u=(t-S[n]+D0)/D0, v=u*u; X.save(); X.beginPath(); X.arc(960,n==1?370:540,1250*v,0,7); X.clip(); SC[n](0); X.restore()      // the next scene opens as a sun
    if(v<1){ X.strokeStyle=AMBER; X.lineWidth=26*(1-v)+2; X.beginPath(); X.arc(960,n==1?370:540,1250*v,0,7); X.stroke() } } }
window.ready=document.fonts.ready.then(()=>{seek(0);return S[8]})
