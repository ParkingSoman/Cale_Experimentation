"""Self-contained comparison of recorded NF4 generations. No web server."""

from lab import OUT, load
from display import HTML
import json
import argparse
from pathlib import Path


def render(sweep=None):
    pointer = load(OUT / "latest-screen.json")
    data = load(pointer["screen"])
    if not data["complete"] or data["config"]["precision"] != "nf4":
        raise ValueError("Finish the NF4 screen")
    groups = []
    cases = []
    for r in data["rows"]:
        c = r["case"]
        res = dict(r["results"])
        res["parent"] = res.pop("clean")
        cases.append(
            dict(
                name=c["skill"],
                prompt=c["prompt"],
                expected=c["gold"],
                answers=res,
                diagnostic=r["diagnostic"],
            )
        )
    groups.append(
        dict(name="Steering transfer", cap=data["config"]["cap"], cases=cases)
    )
    if sweep:
        obj = load(sweep)
        if (
            not obj["complete"]
            or obj["config"]["basis"] != data["config"]["atlas"]
            or obj["config"]["width"] != data["config"]["width"]
        ):
            raise ValueError("incompatible sweep")
        groups.append(
            dict(
                name="Development",
                cap=obj["config"]["cap"],
                cases=[
                    dict(
                        name=r["faculty"] + " · " + r["id"],
                        prompt=r["prompt"],
                        expected=r["answers"][0],
                        answers=r["answers_by_model"],
                    )
                    for r in obj["rows"]
                ],
            )
        )
    out = OUT / "responses.html"
    payload = json.dumps(dict(groups=groups, width=data["config"]["width"])).replace(
        "<", r"\u003c"
    )
    out.write_text(
        HTML.split("<title>")[0]
        + "<title>Cale · Measured responses</title><style>"
        + HTML.split("<style>")[1].split("</style>")[0]
        + PAGE.replace("DATA_JSON", payload)
    )
    return out


PAGE = """article{border:1px solid #dfe4e1;padding:14px;border-radius:9px;min-width:0}article pre{font:15px/1.42 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}article span{float:right;color:#915023;font-size:13px}article .pass{color:#12735f}.grid{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr))}select{width:100%;background:white;color:inherit;border:1px solid #84918b;padding:10px;font:inherit;border-radius:6px}summary{cursor:pointer;margin:15px 0}h2{margin:15px 0 8px}.route{display:flex;gap:2px;margin:5px 0}.route div{flex:1;height:22px;background:#e9ece6;border-radius:2px}.route .change{background:#ca6d34}
</style><main><header><span>CALE / GENERATIONS</span><small>NF4 · PLE OFF</small></header>
<h1>What survived the width cut?</h1>
<p id="summary"></p><nav id="groups"></nav><section><h2 id="score"></h2>
<select id="cases" aria-label="Question"></select><p id="prompt"></p><small id="answer"></small>
<h2>Recorded responses</h2><div class="grid" id="cards"></div>
<details id="extras"><summary>Steering interventions on the parent</summary><div id="edits" class="grid"></div>
<h2>Where routing changed</h2><p>Orange marks a layer whose top eight experts differed between positive and negative pulses, at the last prompt position.</p>
<div id="routes"></div></details>
<aside id="scoring"></aside></section>
<p>Each candidate keeps four residual streams narrow across all 40 layers. The steering candidate fills the rest of the measured steering span with activation PCA. These are exploratory projections. The original expert banks remain on disk.</p></main>
<script>
const data=DATA_JSON, id=x=>document.getElementById(x);
id('summary').textContent="Width 2,048 → "+data.width.toLocaleString("en-US")+" per stream. The uncompressed reference uses the same quantized experts and early shared-expert adjustment.";
const labels={parent:"Parent",steering:"Steering + PCA",pca:"PCA",random:"Random",plus:"Positive",minus:"Negative",remove:"Remove",restore:"Restore",random_plus:"Random positive",random_minus:"Random negative"};
function show(c){
 id("prompt").textContent=c.prompt;id("answer").textContent="Expected · "+c.expected;
 for(const k of ["cards","edits","routes"])id(k).replaceChildren();
 for(const [k,label] of Object.entries(labels)){
 const a=c.answers[k];if(!a)continue;
 const card=document.createElement("article");
 const mark=document.createElement('span'); mark.textContent=a.status+" · "+(a.eos?"EOS":"cut off");mark.className=a.status;card.appendChild(mark);
 const title=document.createElement("strong");title.textContent=label;card.appendChild(title);
 const text=document.createElement("pre");text.textContent=a.text||"∅";card.appendChild(text);
 id(["parent","steering","pca","random"].includes(k)?"cards":"edits").appendChild(card)
 }
 id("extras").hidden=!c.diagnostic;
 if(c.diagnostic)for(const [label,diag] of [["Steering",c.diagnostic],["Random",c.diagnostic.random]]){
 const row=document.createElement("div"); row.className="route";
 id("routes").append(label+" · "+diag.route_switches.length+" layers");
 for(let l=0;l<40;l++){const box=document.createElement("div");box.title="L"+l;if(diag.route_switches.includes(l))box.className="change";row.appendChild(box)}
 id("routes").appendChild(row)}
}
for(const g of data.groups){
 const b=document.createElement("button");b.textContent=g.name;id("groups").appendChild(b);
 b.onclick=()=>{for(const x of id("groups").children)x.setAttribute("aria-pressed",String(x===b));
 const s=id("cases");s.replaceChildren();g.cases.forEach((c,i)=>s.add(new Option(c.name,i)));
 s.onchange=()=>show(g.cases[Number(s.value)]);s.onchange();
 id("score").textContent=["parent","steering","pca","random"].map(k=>labels[k]+" "+g.cases.filter(c=>c.answers[k].status==="pass").length+"/"+g.cases.length).join("  ·  ");
 id("scoring").textContent="Strict grading requires a matching answer and a stop token within "+g.cap+" steps. A cutoff counts as failure even if the first word is correct. The display includes every generated token before the stop or cutoff."}
}
id("groups").firstChild.click()
</script></html>"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, nargs="?")
    print(render(parser.parse_args().sweep))
