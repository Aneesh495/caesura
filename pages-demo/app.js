"use strict";
const $=id=>document.getElementById(id);
const names=["NFKD ligature + special token","NFC combining accent","Lowercase expansion","Explicit word DFA","DFA replacement hulls","NFKD + DFA composition"];
let data,active;
function tile(title,sub,handler){const b=document.createElement("button");b.type="button";b.className="tile";b.append(document.createTextNode(title));const small=document.createElement("small");small.textContent=sub;b.append(small);b.onclick=handler;return b;}
function clear(){for(const b of document.querySelectorAll(".tile"))b.classList.remove("highlight","active");}
function character(i){clear();$("chars").children[i].classList.add("active");const n=active.char_to_token[i];$("charInfo").textContent="Source code point "+i+": native first token "+(n??"none");for(let j=0;j<active.offsets.length;j++){const [a,b]=active.offsets[j];if(a<=i&&i<b)$("tokens").children[j].classList.add("highlight");}$("tokenInfo").textContent=n==null?"No token covers this character.":"Highlighted tokens share this original source position.";}
function token(i){clear();$("tokens").children[i].classList.add("active");const [lo,hi]=active.offsets[i];for(let c=lo;c<hi;c++)$("chars").children[c].classList.add("highlight");$("tokenInfo").textContent="Native token "+i+" · ID "+active.ids[i]+" · hull ["+lo+", "+hi+")";$("charInfo").textContent="Highlighted original characters: "+Array.from(active.text).slice(lo,hi).join("");}
function choose(i){active=data.cases[i];for(const b of $("cases").querySelectorAll("button"))b.setAttribute("aria-pressed",String(Number(b.dataset.index)===i));$("mode").textContent="Normalizer: "+active.normalizer+" · Pre-tokenizer: "+active.scanner+" · "+active.ids.length+" native token IDs";
 $("chars").replaceChildren();$("tokens").replaceChildren();const chars=Array.from(active.text);
 for(let j=0;j<=chars.length;j++){const c=chars[j];const shown=j===chars.length?"END":c===" "?"␠":c==="\t"?"TAB":c;$("chars").append(tile(shown,String(j),()=>character(j)));}
 for(let j=0;j<active.ids.length;j++){const id=active.ids[j],span=active.offsets[j];$("tokens").append(tile(id<256?"0x"+id.toString(16).padStart(2,"0"):"ID"+id,"["+span.join(",")+")",()=>token(j)));}
 character(0);
}
async function start(){try{const r=await fetch("./capture.json");if(!r.ok)throw Error("Native receipt unavailable");data=await r.json();if(data.cases.length!==6)throw Error("Wrong receipt scope");names.forEach((name,i)=>{const b=document.createElement("button");b.type="button";b.dataset.index=i;b.textContent=name;b.onclick=()=>choose(i);$("cases").append(b);});$("source").textContent="Source commit: "+data.source;choose(0);}catch(e){$("error").hidden=false;$("error").textContent="Native evidence is unavailable. No substitute data shown.";}}
start();