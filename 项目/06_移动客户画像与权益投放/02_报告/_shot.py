import asyncio, os, sys
from playwright.async_api import async_playwright
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML='file:///'+os.path.join(HERE,'02_报告','移动客户画像与权益投放_可视化报告.html').replace('\\','/')
OUTD=os.path.join(HERE,'_shots'); os.makedirs(OUTD,exist_ok=True)
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch()
        pg=await b.new_page(viewport={'width':1000,'height':1200},device_scale_factor=2)
        await pg.goto(HTML); await pg.wait_for_timeout(600)
        h=await pg.evaluate('document.body.scrollHeight')
        await pg.screenshot(path=os.path.join(OUTD,'full.png'),full_page=True)
        svgs=await pg.query_selector_all('.fig')
        print('figs:',len(svgs))
        for i,s in enumerate(svgs,1):
            await s.screenshot(path=os.path.join(OUTD,f'fig{i}.png'))
        print('page height',h)
        await b.close()
asyncio.run(main())
