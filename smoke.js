const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
const src=fs.readFileSync(__dirname+'/index.html','utf8').split('<script>')[1].split('function mlpPanel')[0]
const ctx={assert,TextDecoder}
vm.runInNewContext(src+`
assert.equal(D.examples.length,163)
for(let i=0;i<163;i++){
 const p=network(i,47,1)
 assert.equal(p.length,12)
 assert(p.every(x=>x>=0&&x<=1))
 assert(Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-6)
 for(const y of infer(D,i,47,1,-1,-1)){
  assert.equal(y.length,D.days.length)
  assert(y.every((v,j)=>v>=-1e-12&&v<=1+1e-12&&(!j||v<=y[j-1]+1e-8)))
 }
}`,ctx,{timeout:10000})
console.log('PASS: 163 profiles, MLP probabilities and survival curves')
