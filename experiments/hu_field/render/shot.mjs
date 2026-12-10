// usage: node shot.mjs URL OUT.png [jsAfterLoad] [waitMs]
import puppeteer from "puppeteer-core";
const [url, out, js, wait] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: "/usr/bin/google-chrome", headless: "new",
  args: ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--window-size=1400,1000"],
});
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 1000 });
page.on("console", (m) => { const t = m.text(); if (!/DEPRECATED|Babylon.js v/.test(t)) console.log("[page]", t.slice(0, 300)); });
page.on("pageerror", (e) => console.log("[pageerror]", e.message));
await page.goto(url, { waitUntil: "load", timeout: 120000 });
// wait until the status line stops saying Loading
for (let i = 0; i < 240; i++) {
  const st = await page.evaluate(() => document.querySelector("#status")?.textContent || "");
  if (i % 10 == 0) console.log("status:", st.slice(0, 160));
  if (st && !/Loading|loading|Building|building/.test(st) && i > 3) break;
  await new Promise((r) => setTimeout(r, 1000));
}
if (js) { const r = await page.evaluate(`(async () => { ${js} })()`); if (r !== undefined) console.log("js:", JSON.stringify(r).slice(0, 2000)); }
await new Promise((r) => setTimeout(r, Number(wait || 8000)));
await page.screenshot({ path: out });
await browser.close();
