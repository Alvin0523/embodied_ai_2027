process.chdir(__dirname)
const fs=require("fs"),html=fs.readFileSync("GR00T-review.html","utf8");
const controls={},document={getElementById:id=>controls[id]??={value:"",addEventListener(){}},querySelectorAll:()=>[...html.matchAll(/class="record" data-tier="(.*?)" data-topic="(.*?)">(.*?)<\/div><\/div>/g)].map(m=>({dataset:{tier:m[1],topic:m[2]},textContent:m[3]}))};

const el=id=>document.getElementById(id),records=[...document.querySelectorAll('.record')];
function applyFilters(){
const text=el('query').value.toLowerCase().trim(),priority=el('priority').value,topic=el('topic').value;
let count=0;
for(const row of records){
row.hidden=!!((priority&&priority!==row.dataset.tier)||(topic&&topic!==row.dataset.topic)||!row.textContent.toLowerCase().includes(text));
if(!row.hidden)count++;
}
el('count').textContent=count+' / '+records.length;
}
for(const id of ['query','priority','topic'])el(id).addEventListener('input',applyFilters);
el('reset').onclick=()=>{for(const id of ['query','priority','topic'])el(id).value='';applyFilters()};
applyFilters();

function check(n){if(el("count").textContent!==n+" / 100")throw new Error(el("count").textContent)}
check(100);el("query").value="PICES";applyFilters();check(1);el("reset").onclick();check(100);el("priority").value="First tests";applyFilters();check(10);el("topic").value="Geometry";applyFilters();check(1);console.log("Filter checks passed");