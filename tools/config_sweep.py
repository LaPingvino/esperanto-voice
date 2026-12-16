import itertools, json, math, os, statistics
import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig
# Voices: $EOVOICE_VOICES_DIR (default ~/.local/share/piper-voices); eval texts from this repo.
VOICES_DIR=os.environ.get("EOVOICE_VOICES_DIR", os.path.expanduser("~/.local/share/piper-voices"))
EVAL_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")
voices={"gosia":os.path.join(VOICES_DIR, "eo-gosia-medium.onnx"),
"darkman":os.path.join(VOICES_DIR, "eo-darkman-medium.onnx")}
lines=[l.strip() for l in open(os.path.join(EVAL_DIR, "alfabeto.txt")) if l.strip()]
sent=[l.strip() for l in open(os.path.join(EVAL_DIR, "sentences.txt")) if l.strip()][:10]
def audio(v,text,cfg):
    chunks=list(v.synthesize(text,cfg))
    a=np.concatenate([c.audio_float_array for c in chunks]) if chunks else np.zeros(1)
    return a, chunks[0].sample_rate if chunks else 22050
def stats(a,sr):
    # energy, duration, rough F0 via autocorrelation on voiced frames
    dur=len(a)/sr; rms=float(np.sqrt(np.mean(a*a))+1e-9)
    f0s=[]
    frame=int(sr*0.04); hop=int(sr*0.02)
    for i in range(0,max(0,len(a)-frame),hop):
        x=a[i:i+frame]; x=x-np.mean(x)
        if np.sqrt(np.mean(x*x))<0.02: continue
        c=np.correlate(x,x,'full')[len(x)-1:]
        lo,hi=int(sr/400),int(sr/70)
        if hi>=len(c): continue
        lag=lo+int(np.argmax(c[lo:hi]))
        if c[lag]>0.3*c[0]: f0s.append(sr/lag)
    swing=0
    if len(f0s)>5:
        lo,hi=np.percentile(f0s,[10,90]); swing=float(12*math.log2(hi/lo)) if lo>0 else 0
    return dur,rms,swing,statistics.median(f0s) if f0s else 0
results=[]
for name,path in voices.items():
    v=PiperVoice.load(path)
    for ns,nw,ls in itertools.product([0.2,0.35,0.5],[0.6,0.8,1.0],[0.95,1.0,1.05]):
        cfg=SynthesisConfig(noise_scale=ns,noise_w_scale=nw,length_scale=ls)
        for label,texts in [("alfabeto",lines),("sentences",sent)]:
            ds=[];ss=[];rs=[]
            for t in texts:
                a,sr=audio(v,t,cfg); d,r,s,f=stats(a,sr); ds.append(d);rs.append(r);ss.append(s)
            results.append(dict(voice=name,noise_scale=ns,noise_w=nw,length_scale=ls,set=label,
              mean_dur=round(statistics.mean(ds),3),mean_rms=round(statistics.mean(rs),4),
              median_f0_swing_st=round(statistics.median(ss),2)))
            print(results[-1],flush=True)
    # pad-and-trim probe: isolated letters vs carrier
    cfg=SynthesisConfig(noise_scale=0.35)
    for mode in ["bare","carrier"]:
        ds=[]
        for t in lines[:28]:
            text=t if mode=="bare" else f"La litero estas {t}"
            a,sr=audio(v,text,cfg); ds.append(len(a)/sr)
        print("PAD",name,mode,round(statistics.mean(ds),3),flush=True)
        results.append(dict(voice=name,pad_probe=mode,mean_dur=round(statistics.mean(ds),3)))
json.dump(results,open("docs/sweep-results-2026-12-14.json","w"),indent=1)
