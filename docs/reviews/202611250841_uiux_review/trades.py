import json
import math
import time
from probe import Browser,DIR
b=Browser()
g="document.querySelector('.q-tab-panel .js-plotly-plot')"
b.start()
b.tab('1D/2D Sweep')
b.shot('27-sweep-before-run')
b.click('[role=switch]','',expr='[...document.querySelectorAll(".q-tab-panel [role=switch]")][0]')
b.click('button','Run Sweep')
b.wait(f'{g}?._fullLayout?.title?.text?.includes("2D Trade Sweep")',seconds=40)
b.reveal(g)
b.shot('28-2d-sweep')
b.mark('2d sweep plot',f'[{g}._fullLayout.title.text,{g}._fullData.map(t=>[t.name,t.type]),{g}.calcdata.map(c=>c.length)]')
b.select('2D Metric','Surface: IIP3')
b.mark('2d surface selected',f'[{g}._fullLayout.title.text,{g}._fullData[0].name]')
b.tab('Level Ladder')
b.select('Preset','Single-Superhet (L/S-Band)','.q-header')
b.tab('A/B Diff')
b.reveal(f'document.querySelectorAll(".q-tab-panel .js-plotly-plot")[1]')
b.shot('29-ab-bottlenecks')
b.mark('closed sum', 'document.querySelectorAll(".q-tab-panel .js-plotly-plot")[1]._fullData.map(t=>[t.name,Array.from(t.y).reduce((a,v)=>a+(Number(v)||0),0)])')
b.start()
b.tab('LPI')
b.mark('LS LPI', 'document.querySelector(".q-tab-panel").innerText.slice(0,850)')
b.select('Preset','VHF 70-100 MHz','.q-header')
b.mark('VHF LPI', 'document.querySelector(".q-tab-panel").innerText.slice(0,850)')
b.start(1280,720)
b.shot('30-laptop-home')
b.reveal(g)
b.shot('31-laptop-chart')
b.mark('laptop occlusion','[document.querySelector(".q-header").clientHeight,document.querySelector(".q-tabs").clientWidth,document.querySelector(".q-tabs__content").scrollWidth]')
b.start()
b.cdp('Accessibility.enable')
tree=b.cdp('Accessibility.getFullAXTree')['nodes']
for node in tree:
    n=node.get('name',{}).get('value','')
    if not node.get('ignored') and ((node.get('role',{}).get('value','') in ('button','combobox') and (not n or any(key in n for key in ('lna1','Freq','Blk','Settings','Docs','content_copy')))) or n in ('Level Ladder','Solver AuditWarnings')):
        print('AX',node.get('role',{}).get('value'),repr(n))
