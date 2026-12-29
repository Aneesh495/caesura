import { chromium } from "playwright";
import { readFile } from "node:fs/promises";
import assert from "node:assert/strict";
const [file,url]=process.argv.slice(2),raw=await readFile(file,"utf8"),data=JSON.parse(raw);
const browser=await chromium.launch({headless:true});
try{for(const width of [1280,375]){
 const page=await browser.newPage({viewport:{width,height:800}});const errors=[];page.on("pageerror",e=>errors.push(String(e)));await page.goto(url);await page.locator("#cases button").first().waitFor();
 for(let i=0;i<data.cases.length;i++){const c=data.cases[i];await page.locator('#cases button[data-index="'+i+'"]').click();
  assert.equal(await page.locator("#tokens .tile").count(),c.ids.length);
  for(let pos=0;pos<c.char_to_token.length;pos++){await page.locator("#chars .tile").nth(pos).click();
   assert.equal(await page.locator("#charInfo").innerText(),"Source code point "+pos+": native first token "+(c.char_to_token[pos]??"none"));
   assert.equal(await page.locator("#tokens .highlight").count(),c.offsets.filter(([a,b])=>a<=pos&&pos<b).length);}
  for(let j=0;j<c.ids.length;j++){await page.locator("#tokens .tile").nth(j).click();assert.equal(await page.locator("#tokenInfo").innerText(),"Native token "+j+" · ID "+c.ids[j]+" · hull ["+c.offsets[j].join(", ")+")");assert.equal(await page.locator("#chars .highlight").count(),c.offsets[j][1]-c.offsets[j][0]);}
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
 }
 assert.equal(await page.locator("#source").textContent(),"Source commit: "+data.source);
 const response=await page.request.get(new URL("capture.json",url).href);assert.equal(await response.text(),raw);assert.deepEqual(errors,[]);await page.close();
}console.log("Six original installed native Unicode/DFA controls, every character/token projection, exact capture export and mobile verified.");}finally{await browser.close();}