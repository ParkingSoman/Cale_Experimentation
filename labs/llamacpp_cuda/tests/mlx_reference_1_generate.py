"""Reference check, part 1: greedy text and top-8 predictions from the patched llama.cpp.

env: PACK     folder of the published MLX cartridge pack (backbone, PLE, cartridges/, run.py)
     GGUF_DIR folder with <cartridge>/<cartridge>-00001-of-00002.gguf (part 1)
     LLAMA_SERVER  the patched llama-server (part 1)
"""
import json,time,urllib.request,subprocess as sp,sys
import os;PACK=os.environ['PACK'];sys.path.insert(0,PACK)
import os;W=os.getenv('TMPDIR','/tmp')+'/'
import run as p;from pathlib import Path
tok=p.StandaloneQwen4Tokenizer(Path(PACK))
J={'math_6b_k1':['Evaluate the integral from t = 0 to t = pi/2 of (4*cos(t) + 2*sin(t)) dt. End with FINAL: <number>.','What is 7^13 mod 11? End with FINAL: <number>.'],'6b_regex_sql':['SQLite table orders(id, cust, amount, day). Return each cust with their total amount, only totals above 100, largest first.']}
out=[]
for cart,qs in J.items():
    s=sp.Popen([os.getenv('LLAMA_SERVER','llama-server'),'-m',os.environ['GGUF_DIR']+f'/{cart}/{cart}-00001-of-00002.gguf','--port','8099','-ngl','99','-ot','token_embd=CPU','-c','8192','-np','1','-fa','on'],stdout=sp.DEVNULL,stderr=sp.DEVNULL)
    try:
        for _ in range(60):
            try:urllib.request.urlopen(U+'/health',timeout=1);break
            except OSError:time.sleep(.3)
        for q in qs:
            ids=tok.encode_chat([{'role':'user','content':q}],reasoning_effort='low')
            r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/completion',json.dumps(dict(prompt=ids,n_predict=250,temperature=0,n_probs=8,return_tokens=True)).encode(),{'Content-Type':'application/json'}),timeout=60))
            out.append(dict(cart=cart,q=q,ids=ids,gen=[t['id'] for t in r['completion_probabilities']],top=[[(x['id'],x['logprob']) for x in t['top_logprobs']] for t in r['completion_probabilities']]))
    finally:s.terminate();s.wait(20)
json.dump(out,open(W+'gen.json','w'));print([(o['cart'],len(o['ids']),len(o['gen'])) for o in out])
