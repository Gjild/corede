import base64
import json
import sys
import time
import urllib.request
from pathlib import Path
from websockets.sync.client import connect

ROOT = 'http://127.0.0.1:8769'
DIR = Path(__file__).parent
def get_json(url):
    with urllib.request.urlopen(url, timeout=15) as response:
        return json.load(response)

class Browser:
    def __init__(self):
        target = get_json('http://127.0.0.1:8770/json/list')[0]
        self.socket = connect(target['webSocketDebuggerUrl'])
        self.seq = 0
        self.events = []
        for domain in ('Page', 'Runtime', 'Log', 'Network'):
            self.cdp(domain + '.enable')
        self.cdp('Browser.setDownloadBehavior', behavior='allow', downloadPath=str(DIR))
    def cdp(self, method, **params):
        self.seq += 1
        self.socket.send(json.dumps(dict(id=self.seq, method=method, params=params)))
        while True:
            msg = json.loads(self.socket.recv(timeout=25))
            if msg.get('id') == self.seq:
                if 'error' in msg:
                    raise RuntimeError(msg['error'])
                return msg.get('result', {})
            if msg.get('method') in ('Runtime.exceptionThrown', 'Log.entryAdded', 'Network.loadingFailed'):
                self.events.append(msg)
    def js(self, expr):
        r = self.cdp('Runtime.evaluate', expression=expr, awaitPromise=True, returnByValue=True, userGesture=True)
        if 'exceptionDetails' in r:
            raise RuntimeError(r['exceptionDetails'])
        return r['result'].get('value')
    def wait(self, expr, seconds=14):
        limit = time.monotonic() + seconds
        while time.monotonic() < limit:
            result = self.js(expr)
            if result:
                return result
            time.sleep(.10)
        raise RuntimeError(f'Timed out waiting for {expr}')
    def el(self, selector, value=None):
        if value is None:
            return f'document.querySelector({json.dumps(selector)})'
        return f'[...document.querySelectorAll({json.dumps(selector)})].find(e=>e.textContent.replace(/\\s+/g," ").includes({json.dumps(value)}))'
    def click(self, selector=None, value=None, *, expr=None, position='center'):
        el = expr or self.el(selector, value)
        self.wait(f'Boolean({el})')
        self.js(f'({el}).scrollIntoView({{block:"{position}",inline:"center"}})')
        time.sleep(.16)
        x, y, top = self.js(f'(()=>{{const r=({el}).getBoundingClientRect(); const x=(Math.max(0,r.left)+Math.min(innerWidth,r.right))/2; const y=(Math.max(0,r.top)+Math.min(innerHeight,r.bottom))/2;return [x,y,document.elementFromPoint(x,y)?.outerHTML.slice(0,180)]}})()')
        self.cdp('Input.dispatchMouseEvent',type='mousePressed', x=x, y=y, button='left', clickCount=1)
        self.cdp('Input.dispatchMouseEvent',type='mouseReleased', x=x, y=y, button='left', clickCount=1)
        time.sleep(.33)
        return top
    def tab(self, value):
        self.click('[role=tab]',value)
        self.wait(f'({self.el("[role=tab]",value)}).getAttribute("aria-selected")==="true"')
        time.sleep(.45)
    def select(self, label, option, context=''):
        self.click(expr=f'({self.el(context + " .q-select",label)}).querySelector(".q-select__dropdown-icon")')
        self.click('.q-menu .q-item',option)
    def shot(self, name, scroll=None):
        if scroll is not None:
            self.js(f'window.scrollTo(0,{scroll})')
        time.sleep(.22)
        data=self.cdp('Page.captureScreenshot')['data']
        (DIR/f'{name}.png').write_bytes(base64.b64decode(data))
    def mark(self, name, expr):
        print(name, json.dumps(self.js(expr),ensure_ascii=False))
    def view(self, width=1440,height=900):
        self.cdp('Emulation.setDeviceMetricsOverride',width=width,height=height,deviceScaleFactor=1,mobile=False)
        time.sleep(.30)
    def start(self, width=1440,height=900, url=ROOT):
        self.view(width,height)
        self.cdp('Page.navigate',url=url)
        self.wait("document.querySelector('.js-plotly-plot')?._fullLayout?.title?.text")
        time.sleep(.7)
    def key(self, key, **rest):
        self.cdp('Input.dispatchKeyEvent',type='keyDown',key=key,**rest)
        self.cdp('Input.dispatchKeyEvent',type='keyUp',key=key,**rest)
        time.sleep(.4)
    def type(self, value):
        self.cdp('Input.insertText',text=value)
        time.sleep(.32)
    def reveal(self, expr):
        self.js(f'({expr}).scrollIntoView({{block:"center",inline:"center"}})')
        time.sleep(.3)

if __name__ == '__main__':
    b=Browser()
    b.start()
    b.shot('01-desktop-home')
    b.mark('top body', 'document.body.innerText.slice(0,1700)')
    b.mark('geometry', '({viewport:[innerWidth,innerHeight], doc:[document.documentElement.scrollWidth,document.documentElement.scrollHeight],els:[...document.querySelectorAll("header,.q-tabs,.q-scrollarea,.js-plotly-plot,.q-table__container")].map(e=>[e.className?.toString(),Math.round(e.getBoundingClientRect().top),e.clientWidth,e.scrollWidth,e.clientHeight])})')
    b.reveal("document.querySelector('.js-plotly-plot')")
    b.shot('02-desktop-ladder')
    b.reveal("document.querySelector('.q-table__container')")
    b.shot('03-desktop-table')
    b.mark('table overflow', '[...document.querySelectorAll(".q-table__middle,.q-scrollarea__container,.q-scrollarea__thumb--h,.q-scrollarea__bar--h")].map(e=>[e.className,e.clientWidth,e.scrollWidth,getComputedStyle(e).overflowX,getComputedStyle(e).opacity])')
    b.start(390,844)
    b.shot('04-narrow-home')
    b.reveal("document.querySelector('.js-plotly-plot')")
    b.shot('05-narrow-ladder')
    b.mark('mobile geometry', '({viewport:[innerWidth,innerHeight], doc:[document.documentElement.scrollWidth,document.documentElement.scrollHeight],els:[...document.querySelectorAll("header,.q-tabs,.q-scrollarea,.js-plotly-plot,.q-table__container")].map(e=>[e.className?.toString(),Math.round(e.getBoundingClientRect().top+scrollY),e.clientWidth,e.scrollWidth,e.clientHeight])})')
    print('events',b.events[-12:])
