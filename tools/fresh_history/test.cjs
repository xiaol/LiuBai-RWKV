const {pathToFileURL}=require('node:url'), path=require('node:path')
const {chromium}=require('playwright'),assert=require('node:assert/strict')
;(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--mute-audio']})
try {
 const p=await browser.newPage({viewport:{width:1100,height:980}})
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 await p.goto(pathToFileURL(path.resolve(process.argv[2], 'listen.html')).href)
 const ready=()=>p.waitForFunction(()=>document.querySelector('audio').readyState>=2)
 await ready()
 const info=()=>p.locator('audio').evaluate(a=>[a.duration,a.currentTime,a.paused,a.getAttribute('src')])
 assert.equal((await info())[0],120)
 await p.locator('#cues button').nth(1).click()
 await p.waitForFunction(()=>document.querySelector('audio').currentTime>70)
 for(let i=0;i<4;i++){
  await p.selectOption('#seed',{index:i})
  await ready()
  for(let j=0;j<9;j++){
   const before=(await info())[1]
   await p.locator('button').nth(j).click()
   await ready()
   const [dur,t,paused,file]=await info()
   assert.equal(dur,120)
   assert.equal(file,j===8?'bridge-'+i+'.flac':'take-'+i+'-'+j+'.flac')
   assert(!paused&&Math.abs(t-before)<2)
  }
 }
 await p.keyboard.press('2');await ready();assert.equal((await info())[3],'take-3-2.flac')
 await p.selectOption('#view',{index:1})
 assert.equal(await p.locator('#rows tr').count(),8)
 await p.setViewportSize({width:390,height:844})
 assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 assert.deepEqual(errors,[])
 console.log('36 playable 2-minute FLACs, playback position, seed selector, shortcuts and mobile layout passed')
}finally{await browser.close()}
})()
