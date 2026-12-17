"""Takes the two interface pictures for the paper. Uses the invented example patient only, and nothing leaves your computer.

    python analysis/make_screens.py
"""
import base64, json, os, shutil, socket, struct, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R/"SAFE_TO_SHARE_V2"; PORT = 8571
P = [os.environ.get(k, "") for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
C = [os.path.join(p, q) for p in P if p for q in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe")]+[os.environ.get("BROWSER_PATH", "")]
B = next((c for c in C if c and os.path.exists(c)), None)
if not B: sys.exit("Chrome or Edge was not found. Run: streamlit run analysis/app.py, and take the two screenshots by hand.")
S = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(R/"analysis"/"app.py"), "--server.port", str(PORT), "--server.address", "127.0.0.1", "--server.headless", "true", "--theme.base", "light", "--browser.gatherUsageStats", "false"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try: socket.create_connection(("127.0.0.1", PORT), 1).close(); break
        except OSError: time.sleep(1)
    else: sys.exit("The app did not start. Run: streamlit run analysis/app.py to see why.")
    d = tempfile.mkdtemp(); W = subprocess.Popen([B, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", f"--user-data-dir={d}", f"--remote-debugging-port={PORT+1}", "--remote-allow-origins=*", "about:blank"]+(["--no-sandbox"] if os.name != "nt" else []), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def go():
        for _ in range(60):
            try: T = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT+1}/json", timeout=5).read()); break
            except Exception: time.sleep(1)
        path = next(t for t in T if t["type"] == "page")["webSocketDebuggerUrl"].split(str(PORT+1), 1)[1]; k = socket.create_connection(("127.0.0.1", PORT+1), 120)
        k.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT+1}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()); q = k.makefile("rb")
        while q.readline() not in (b"\r\n", b""): pass
        c = [0]
        def read():
            out = b""
            while True:
                h = q.read(2); n = h[1] & 127; n = struct.unpack(">H", q.read(2))[0] if n == 126 else struct.unpack(">Q", q.read(8))[0] if n == 127 else n; out += q.read(n)
                if h[0] & 128: return out
        def call(method, **p):
            c[0] += 1; s = json.dumps(dict(id=c[0], method=method, params=p)).encode(); x = os.urandom(4); n = len(s)
            k.sendall(bytes([129])+(bytes([128 | n]) if n < 126 else bytes([254])+struct.pack(">H", n))+x+bytes(v ^ x[i % 4] for i, v in enumerate(s)))
            while True:
                r = json.loads(read())
                if r.get("id") == c[0]: return r.get("result", {})
        js = lambda e: call("Runtime.evaluate", expression=e, returnByValue=True)
        for n, ready in (("entry", "document.querySelectorAll('[data-testid=stDataFrame] canvas').length>=2"), ("result", "[...document.querySelectorAll('img')].some(i=>i.naturalWidth>300)")):
            call("Emulation.setDeviceMetricsOverride", width=1250, height=1400, deviceScaleFactor=2.5, mobile=False); call("Page.navigate", url=f"http://127.0.0.1:{PORT}/?demo={n}")
            for _ in range(180):
                time.sleep(1)
                if (js(ready)).get("result", {}).get("value"): break
            else: print(f"Picture '{n}' did not load. Run the app and take it by hand."); continue
            time.sleep(4); h = (js("Math.ceil(Math.max(...[...document.querySelectorAll('[data-testid=stElementContainer]')].map(e=>e.getBoundingClientRect().bottom)))+20"))["result"]["value"]
            f = OUT/f"screen_{n}.png"; f.write_bytes(base64.b64decode((call("Page.captureScreenshot", format="png", clip=dict(x=0, y=0, width=1250, height=h, scale=1)))["data"])); print("Saved", f)
    try: go()
    finally: W.terminate(); time.sleep(1); shutil.rmtree(d, ignore_errors=True)
finally: S.terminate()
