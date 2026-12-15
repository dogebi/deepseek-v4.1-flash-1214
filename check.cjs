// 브라우저에서 주요 화면 동작을 확인합니다.
const {chromium}=require('C:/Users/BS-AI/AppData/Local/npm-cache/_npx/705bc6b22212b352/node_modules/playwright');
(async()=>{const b=await chromium.launch({executablePath:'C:/Users/BS-AI/AppData/Local/ms-playwright/chromium-1255/chrome-win64/chrome.exe',args:['--enable-unsafe-swiftshader']});const p=await b.newPage();p.on('pageerror',e=>console.log('ERROR',e.message));await p.goto('http://localhost:8776');await p.waitForTimeout(3000);console.log(await p.title());await b.close();})();
