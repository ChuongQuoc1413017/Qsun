"""Soundtrack of the Qsun video: soft pad, plucked arpeggio, bass and light drums at 96 beats per minute (NumPy only)"""
import numpy as np, wave
R=48000; T=80; B=.625; n=R*T; rng=np.random.default_rng(0); dry=np.zeros((n+R*6,2)); f=lambda m:440*2**((m-69)/12)
def add(s,t,pan=0,g=1.,out=dry):
    i=int(t*R); s=s[:len(out)-i]; out[i:i+len(s)]+=g*s[:,None]*np.array([np.sqrt((1-pan)/2),np.sqrt((1+pan)/2)])
def pad(m,d):
    t=np.arange(int(R*(d+1.2)))/R; s=sum(np.sin(2*np.pi*f(m)*h*t*(1+c)+p)/h**1.9 for h in (1,2,3,4) for c,p in ((-.0016,0),(.0016,1.7),(0,3.1)))
    return s*np.clip(t/.7,0,1)*np.clip((d+1.2-t)/1.2,0,1)**1.5
def pluck(m,d=1.3):
    t=np.arange(int(R*d))/R; return sum(np.sin(2*np.pi*f(m)*h*t)*np.exp(-t*(3.2+2.6*h))/h**1.3 for h in range(1,6))*np.clip(t/.004,0,1)
def bell(m,d=3.5):
    t=np.arange(int(R*d))/R; return (np.sin(2*np.pi*f(m)*t+1.2*np.exp(-t*4)*np.sin(2*np.pi*f(m)*3.01*t))*np.exp(-t*1.6))*np.clip(t/.003,0,1)
def bass(m,d):
    t=np.arange(int(R*d))/R; return np.tanh(1.4*np.sin(2*np.pi*f(m)*t)+.25*np.sin(4*np.pi*f(m)*t))*np.clip(t/.01,0,1)*np.clip((d-t)/.12,0,1)
def kick():
    t=np.arange(int(R*.32))/R; return np.sin(2*np.pi*(48*t+(1-np.exp(-t*34))*2.6))*np.exp(-t*11)
def hat():
    t=np.arange(int(R*.07))/R; return np.diff(rng.normal(size=len(t)+1))*np.exp(-t*70)
CH=[(50,[62,66,69,73]),(45,[61,64,69,71]),(47,[62,66,69,71]),(43,[62,66,67,71])]                    # D, A, Bm, G with colour notes
AR=[0,2,1,3,2,3,1,2]
for b in range(32):
    t=b*4*B; root,c=CH[b%4]; last=b>=31
    if last: root,c=CH[0]
    for i,m in enumerate(c): add(pad(m,4*B),t,(-.6,.6,-.25,.25)[i],.035)
    if 1<=b<31:
        for k in range(8): add(pluck(c[AR[k]]+(12 if b%2 and k in(3,7) else 0)),t+k*B/2,.5*np.sin(k*1.9+b),(.07 if b<3 else .10)*(1 if k%2==0 else .75))
    if 3<=b<30 and b not in(12,13):
        for k,d in ((0,1.5),(1.5,.5),(2,2)): add(bass(root-12,d*B*.95),t+k*B,0,.15)
    if 3<=b<29 and b not in(8,12,13):
        for k in range(4): add(kick(),t+k*B,0,.26)
        for k in range(8): add(hat(),t+k*B/2,.3,.012 if k%2==0 else .026)
for s,m in zip((0.35,7.5,20,30,40,55,65,72.5),(74,78,81,78,86,81,78,86)): add(bell(m),s,-.2,.10); add(bell(m+7),s+B/2,.3,.06)
for k in range(5): add(bell((74,76,78,81,86)[k],1.5),40.9+2.7*k,.2,.05)                              # one per application
for s in (7.5,20,30,40,55,65,72.5):                                                                  # air under each opening sun
    d=.9; t=np.arange(int(R*d))/R; w=np.cumsum(rng.normal(size=len(t))); w-=np.convolve(w,np.ones(301)/301,'same'); w/=np.abs(w).max(); add(w*(t/d)**2.5*np.clip((d-t)/.12,0,1),s-.75,0,.16)
wet=np.zeros_like(dry); L=int(R*2.2); e=np.exp(-np.arange(L)/R*2.9); N=2**int(np.ceil(np.log2(len(dry)+L)))   # reverb: decaying noise
for c in range(2): h=np.convolve(rng.normal(size=L)*e,np.ones(6)/6,'same'); h/=np.sqrt((h**2).sum()); wet[:,c]=np.fft.irfft(np.fft.rfft(dry[:,c],N)*np.fft.rfft(h,N),N)[:len(dry)]
x=(dry+.32*wet)[:n]; x*=.8/np.abs(x).max()*1.25; x=np.tanh(x)*.9; tt=np.arange(n)/R; x*=(np.clip(tt/.3,0,1)*np.clip((T-.1-tt)/2.6,0,1))[:,None]
print('peak',np.abs(x).max().round(3),'rms per 10 s',[float(np.sqrt((x[i*R*10:(i+1)*R*10]**2).mean()).round(3)) for i in range(8)])
w=wave.open('music.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(R); w.writeframes((x*32767).astype('<i2').tobytes()); w.close()
