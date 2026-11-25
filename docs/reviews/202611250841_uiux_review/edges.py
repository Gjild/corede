import json
import time
import traceback
from probe import Browser, DIR
b=Browser()
g="document.querySelector('.q-tab-panel .js-plotly-plot')"
context='document.querySelector(".q-tab-panel .bg-slate-100")?.innerText'
def field(label, context=''):
    return f'({b.el(context+" label.q-field", label)}).querySelector("input")'
def edit(label,value,context='',commit=True):
    node=field(label,context)
    b.click(expr=node)
    b.key('a',code='KeyA',modifiers=2,windowsVirtualKeyCode=65)
    if value:
        b.type(value)
    else:
        b.key('Backspace',code='Backspace',windowsVirtualKeyCode=8)
    if commit:
        b.key('Enter',code='Enter',windowsVirtualKeyCode=13)
    return node
def card(id):
    return b.el('.q-scrollarea [role=button]',id)
def check(name, fn):
    print('\nEDGE',name)
    try: fn()
    except Exception: traceback.print_exc(limit=4)
def bw():
    b.start()
    b.select('Preset','Dual-Superhet ELINT','.q-header')
    b.mark('before BW',context)
    b.click('button','Chain BW')
    b.mark('popover BW','[...document.querySelectorAll(".q-menu input")].map(e=>e.value)')
    b.shot('17-elint-stale-bw',0)
    b.click('.q-menu button','Apply')
    b.mark('after no-op apply',context)
    b.shot('18-elint-changed-bw',0)
    b.click('.q-menu button','Align to Spec')
    b.mark('after align',context)
def baseline():
    b.start()
    b.click(expr=card('lna1'))
    edit('Gain (dB)','27.25','aside')
    b.tab('SVG & Code')
    b.mark('before rebasing','document.querySelector(".q-tab-panel pre").innerText.split("\\n").filter(e=>e.includes("27.25"))')
    b.click('button','Set Baseline A')
    b.mark('after rebasing',f'[document.querySelector(".q-tab-panel pre").innerText,({card("lna1")}).innerText]')
    b.reveal('document.querySelector(".q-tab-panel pre")')
    b.shot('19-override-after-baseline')
def warnings():
    b.start()
    b.tab('Spurs')
    b.mark('default spurs', 'document.querySelector(".q-tab-panel").innerText.slice(0,680)')
    b.tab('Level Ladder')
    b.click('div.q-expansion-item .q-item','Solver AuditWarnings')
    b.mark('first warnings','document.querySelector(".q-expansion-item").innerText.slice(0,6000)')
    b.select('Preset','Dual-Superhet ELINT','.q-header')
    b.mark('after preset expanded', 'document.querySelector(".q-expansion-item")?.innerText.slice(0,6000)')
    b.reveal('document.querySelector(".q-expansion-item")')
    b.shot('20-elint-prior-warning')
    b.tab('Spurs')
    b.tab('Level Ladder')
    b.mark('after new solver run','document.querySelector(".q-expansion-item")?.innerText.slice(0,6000)')
def stage():
    b.start()
    expr=card('bal1')
    p=f'({expr}).closest(".q-scrollarea").querySelector(".q-scrollarea__container")'
    b.reveal(expr)
    time.sleep(.3)
    b.mark('scroll prior to open',p+'.scrollLeft')
    b.click(expr=expr)
    b.wait('document.querySelector("aside")?.innerText.includes("bal1 (balun)")')
    b.mark('scroll after open',f'[{p}.scrollLeft,document.activeElement.tagName]')
    b.shot('21-stage-jump')
    b.start()
    b.js(f'({card("lna1")}).focus()')
    b.key('Enter',code='Enter',windowsVirtualKeyCode=13)
    b.mark('focus after keyboard activation','[document.activeElement.tagName,document.activeElement.getAttribute("aria-label"),document.querySelector("aside")?.innerText.slice(0,32)]')
    b.key('Tab',code='Tab',windowsVirtualKeyCode=9)
    b.mark('next keyboard destination','[document.activeElement.tagName,document.activeElement.closest("aside")!==null,document.activeElement.outerHTML.slice(0,200)]')
    # Inspect one bypass/action round trip through the same native drawer.
    b.click('aside button','Bypass')
    b.mark('bypassed',f'({card("lna1")}).innerText')
    b.click('aside button','Un-bypass')
    b.mark('restored',f'({card("lna1")}).innerText')
def auto():
    b.start()
    b.click(expr=card('dsa1'))
    b.click('aside button','Delete')
    b.click('button','Auto-Level')
    node=f'({b.el(".q-menu .q-select","Target Stage")}).querySelector(".q-select__dropdown-icon")'
    b.click(expr=node)
    b.mark('targets after deletion','[...document.querySelectorAll(".q-menu .q-item")].map(e=>e.innerText)')
    b.key('Escape',code='Escape',windowsVirtualKeyCode=27)
    b.click('.q-menu button','Run Leveler')
    b.mark('run with removed target','document.querySelector(".q-notifications")?.innerText')
def report():
    b.start()
    b.select('Preset','Dual-Superhet ELINT','.q-header')
    b.tab('SVG & Code')
    b.reveal('document.querySelector(".q-tab-panel .q-scrollarea")')
    b.shot('22-elint-system-svg')
    b.mark('svg sizing','[...document.querySelectorAll(".q-tab-panel .q-scrollarea")].map(e=>[e.clientWidth,e.clientHeight,e.querySelector("svg")?.getBoundingClientRect().width,e.querySelector("svg")?.getBoundingClientRect().height])')
    b.click('button','Download Active-Path SVG')
    b.click('button','Download System SVG')
    b.tab("Rev A & Report")
    b.click('button','Download PDR/CDR')
    deadline=time.monotonic()+18
    while not list(DIR.glob('Dual*report.html')) and time.monotonic()<deadline:
        time.sleep(.25)
    b.mark('ELINT report feedback','document.querySelector(".q-notifications")?.innerText')
    for file in sorted(DIR.glob('*report.html')):
        b.cdp('Page.navigate',url=file.as_uri())
        b.wait("document.querySelector('.corede-stage-table') && document.readyState === 'complete'")
        b.shot('23-report-'+file.name[:4])
        b.mark('report SVG geometry '+file.name,'[...document.querySelectorAll(".svg-wrap svg")].map(e=>[e.parentElement.clientWidth,e.clientWidth,e.getAttribute("viewBox")])')
        section='[...document.querySelectorAll("h2")].find(e=>e.innerText.startsWith("8."))'
        b.reveal(section)
        b.shot('24-report-diagrams-'+file.name[:4])
        data=b.cdp('Page.printToPDF',printBackground=False,preferCSSPageSize=True)['data']
        import base64
        file.with_suffix('.pdf').write_bytes(base64.b64decode(data))
for name,fn in [('chain bandwidth',bw),('baseline/export',baseline),('warning context',warnings),('stage and keyboard',stage),('leveler',auto),('SVG and PDF',report)]:
    check(name,fn)
