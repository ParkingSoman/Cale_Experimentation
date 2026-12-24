"""Offline report for the NF4 discovery checkpoint. No model inference."""

from pathlib import Path
import json
import argparse
from inspect_fit import inspect
from pack import mapped
from steer import candidate_vectors


def render(root):
    data = inspect(root)
    if not data["partial"] or "split_half_energy" not in data:
        raise ValueError("supply the checkpoint folder with four pairs per skill")
    x = (
        mapped(root / "prefill.safetensors", "trace-residual").astype("u4") << 16
    ).view("f")
    _, a = candidate_vectors(x.reshape(len(x) // 8, 4, 2, *x.shape[1:]))
    data["agreement"] = a.tolist()
    out = root / "geometry.html"
    out.write_text(HTML.replace("REPORT_JSON", json.dumps(data)))
    return out


HTML = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cale · Residual geometry</title>
<style>
*{box-sizing:border-box}body{background:#f6f6f0;color:#202f30;font:16px/1.5 system-ui;margin:0}main{max-width:980px;padding:42px 5% 70px;margin:auto}
header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #c3ccc7;padding-bottom:13px}
header,b,small{font:600 12px ui-monospace,monospace;letter-spacing:.04em}small{color:#49635a}h1{font:normal clamp(32px,5vw,54px)/1.04 Georgia;letter-spacing:-.03em;margin-bottom:15px}
h2{font:normal 26px Georgia;margin:0}p{max-width:760px}section{margin-top:24px;padding:24px;background:white;border-radius:14px;border:1px solid #dce0da}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:18px 0}button{background:white;font:inherit;cursor:pointer;border:1px solid #b7c3bd;border-radius:6px;padding:5px 14px;color:inherit}
button[aria-pressed=true]{background:#194f49;color:white;border-color:#194f49}
.row{display:grid;grid-template-columns:minmax(105px,150px) 1fr 62px;align-items:center;gap:10px;font-size:14px;margin:14px 0}
.rail{background:#edece6;border-radius:4px;overflow:hidden}.bar{height:16px;background:#829796}output{font:14px ui-monospace,monospace;text-align:right}
#heat{display:grid;gap:3px;overflow:auto;font:12px ui-monospace,monospace;align-items:center;text-align:center}
#heat button{height:29px;border:0;border-radius:3px;padding:0}#heat button:hover,#heat button:focus-visible{outline:2px solid #ed823e;outline-offset:-2px}
#detail{font:14px ui-monospace,monospace;margin:14px 0;color:#194f49}aside{padding:14px 0 0;border-top:1px solid #dadfd7;color:#425852;font-size:14px}
@media(max-width:620px){section{padding:16px}.row{font-size:12px;grid-template-columns:100px 1fr 53px}button{font-size:14px}}
</style>
<main><header><span>CALE / REASONING BASIS</span><small>QWEN4 · NF4 · PLE OFF</small></header>
<h1>How much of the signal repeats?</h1>
<p id="intro"></p>
<section><h2>Energy captured on the other half</h2>
<p>Choose the number of directions. Each bar shows the fraction of the held-out contrast captured at that width.</p>
<nav id="budgets"></nav><div id="bars"></div><p id="difference" aria-live="polite"></p>
<aside>Four problems per skill. Fit on alternating problems and test on the other two, then swap. The same prompt templates appear on both sides. Paired PCA sees the task and direct-read differences. The shuffled control averages all 23 ways to mismatch the four skills between the two training problems.</aside></section>
<section><h2>Where the two halves agree</h2><nav id="skills"></nav><div id="heat"></div><div id="detail" aria-live="polite"></div>
<aside>Each square compares directions at one layer and stream. Darker green means higher cosine similarity. Orange indicates negative similarity. Select a square for its value. A repeatable direction can encode vocabulary or formatting.</aside></section>
<p><b>INTERPRETATION</b></p><p>This measures geometric repeatability on discovery prompts. It cannot tell us whether the directions control reasoning, whether removing them harms an answer or whether generation survives compression.</p>
</main><script>
const data=REPORT_JSON;
const byId=id=>document.getElementById(id);
byId("intro").textContent="A snapshot of the first "+data.layers+" of 40 layers, all four residual streams and 32 prompts. We compare reasoning tasks with direct reads of the same answers.";
function controls(id,labels,initial,render){
const nav=byId(id);
for(const label of labels){const b=document.createElement('button');b.textContent=label;
b.onclick=()=>{for(const other of nav.children)other.setAttribute('aria-pressed',String(other===b));render(label)};
nav.appendChild(b);if(label===initial)b.click()}
}
controls("budgets",Object.keys(data.split_half_energy),"32",w=>{
let row=data.split_half_energy[w];byId("bars").replaceChildren();
for(const [key,label] of Object.entries({steering:"Steering",paired_pca:"Paired PCA",shuffled_mean:"Shuffled skills",pca:"Activation PCA",random:"Random"})){
let n=row[key]*100;
let el=document.createElement("div");el.className="row";el.innerHTML='<span>'+label+'</span><div class="rail"><div class="bar" style="width:'+n+'%;background:'+({steering:"#197968",paired_pca:"#cf7b43"}[key]||"#859b9a")+'"></div></div><output>'+n.toFixed(1)+'%</output>';byId("bars").appendChild(el)}
const diff=(row.steering-row.paired_pca)*100;byId("difference").textContent="Steering captures "+Math.abs(diff).toFixed(1)+" percentage points "+(diff<0?"less":"more")+" than paired PCA at "+w+" dimensions."
});
const names=Object.keys(data.skills);
controls("skills",names,"deduction",name=>{
const h=byId("heat");h.replaceChildren();h.style.gridTemplateColumns="33px repeat("+data.layers+",minmax(18px,1fr))";
const add=t=>{const e=document.createElement("span");e.textContent=t;h.appendChild(e)};
add("L");for(let l=0;l<data.layers;l++)add(l);
for(let s=0;s<4;s++){add("S"+s);for(let l=0;l<data.layers;l++){
const n=data.agreement[names.indexOf(name)][l][s],b=document.createElement("button");
b.style.background=n>=0?"rgba(16,105,88,"+n*n+")":"rgba(223,119,58,"+(-n)+")";
b.title="Layer "+l+" · Stream "+s+" · Cosine "+n.toFixed(4);b.setAttribute("aria-label",b.title);
b.onclick=b.onmouseenter=b.onfocus=()=>byId("detail").textContent=b.title;h.appendChild(b)
}}
byId("detail").textContent="Median cosine "+data.skills[name].median_cosine;
});
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(render(p.parse_args().root))
