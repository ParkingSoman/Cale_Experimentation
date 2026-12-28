"""Reference check, part 2: the original MLX code reads the same text and is compared at every position.

Loads the experts of one layer at a time, so it fits in 8 GB of VRAM.

env: PACK     folder of the published MLX cartridge pack (backbone, PLE, cartridges/, run.py)
     GGUF_DIR folder with <cartridge>/<cartridge>-00001-of-00002.gguf (part 1)
     LLAMA_SERVER  the patched llama-server (part 1)
"""
import os,sys,time,json;P=os.environ['PACK'];sys.path.insert(0,P)
from pathlib import Path
import numpy as np,mlx.core as mx,core_moe as cm,run as p
import os;W=os.getenv('TMPDIR','/tmp')+'/'
Block,PB=cm.HyperSinkMLPBlock,cm.PackedBucketed1Shot;orig_from=PB.from_state_dict;cur={}
class Lazy:  # loads the experts of one layer, runs it, frees them
    def __init__(s,orig,stub,live,**kw):s.a=(orig,stub,live,kw)
    def __call__(s,x):
        orig,(lm,pref,d),live,kw=s.a;t={}
        for f in cur['shards']:t.update({k:v for k,v in mx.load(f).items() if k.startswith(pref+'.')})
        y=Block(orig,orig_from(t,lm,prefix=pref,d_model=d),live,**kw)(x);mx.eval(y);del t;mx.clear_cache();return y
cm.HyperSinkMLPBlock=Lazy;PB.from_state_dict=staticmethod(lambda t,lm,prefix,d_model:(lm,prefix,d_model))
for o in json.load(open(W+'gen.json')):
    T=time.time();cd=Path(P)/'cartridges'/o['cart'];cur['shards']=[str(cd/f) for f in json.load(open(cd/'cartridge_meta.json'))['moe_shards']]
    m,tok,_=p.load_cartridge_model(Path(P),cd);n=len(o['ids'])
    lg=m.language_model(mx.array([o['ids']+o['gen'][:-1]])).logits[0,n-1:].astype(mx.float32);lp=np.array(lg-mx.logsumexp(lg,axis=-1,keepdims=True))
    top=np.argsort(-lp,-1)[:,:8];g=np.array(o['gen']);N=len(g)
    ov=np.mean([len(set(top[i])&{a for a,_ in o['top'][i]}) for i in range(N)]);d=np.array([abs(lp[i,o['top'][i][0][0]]-o['top'][i][0][1]) for i in range(N)])
    print(o['cart'],'positions',N,'same top token',int((top[:,0]==g).sum()),'top-8 overlap',round(ov,2),'logprob diff median',round(float(np.median(d)),3),'p95',round(float(np.quantile(d,.95)),3),'| s',round(time.time()-T),flush=True)
    del m,lg;mx.clear_cache()
