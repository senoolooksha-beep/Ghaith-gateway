"""غيث gateway - POST /chat in front of Gemini, Groq and DeepSeek, plus a key admin page.

Standard library only: python3 app.py. No secrets in this file.

Env:
  ADMIN_PASSWORD    password for /admin (required)
  CLIENT_KEY        optional bootstrap key; if set, it is guaranteed to exist at boot
  GEMINI_KEYS       comma-separated Gemini API keys
  GROQ_KEYS         comma-separated Groq keys
  DEEPSEEK_KEYS     comma-separated DeepSeek keys
  RATE_PER_MINUTE   requests per IP per minute (default 20)
  KEY_RATE_PER_MIN  requests per key per minute (default 30)
  DATA_FILE         where the hashed key list lives (default ./keys.json)
  PORT              listen port (default 8080)
"""

import hashlib
import html
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from base64 import b64decode, b64encode
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "").strip()
BOOTSTRAP_KEY = os.environ.get("CLIENT_KEY", "").strip()
GEMINI_KEYS = [k.strip() for k in os.environ.get("GEMINI_KEYS", "").split(",") if k.strip()]
GROQ_KEYS = [k.strip() for k in os.environ.get("GROQ_KEYS", "").split(",") if k.strip()]
DEEPSEEK_KEYS = [k.strip() for k in os.environ.get("DEEPSEEK_KEYS", "").split(",") if k.strip()]
RATE_PER_MINUTE = int(os.environ.get("RATE_PER_MINUTE", "20"))
KEY_RATE_PER_MIN = int(os.environ.get("KEY_RATE_PER_MIN", "30"))
DATA_FILE = os.environ.get("DATA_FILE", "keys.json")
PORT = int(os.environ.get("PORT", "8080"))

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
GEMINI_VARIANTS = [
    ("gemini-3.5-flash-lite", "level_low"),
    ("gemini-3.5-flash-lite", None),
    ("gemini-4-hydrogen", None),
    ("gemini-flash-latest", None),
]
GROQ_CHAT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = "https://api.groq.com/openai/v1/models"
GROQ_PREFERRED = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile",
                  "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
DEEPSEEK_CHAT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"

MAX_BODY = 400_000
MAX_MESSAGE = 8_000
MAX_HISTORY = 20
LAST_USED_WRITE_EVERY = 60.0

_lock = threading.Lock()
_rate_ip = {}
_rate_key = {}
_groq_model = None
_keys = []


class ProviderError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or code)
        self.code = code
        self.message = message


# ---------------------------------------------------------------- key store

def _hash(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_keys():
    global _keys
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            _keys = data
    except Exception:
        _keys = []


def save_keys():
    tmp = DATA_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_keys, f)
    os.replace(tmp, DATA_FILE)


def new_key():
    return "ghi" + secrets.token_urlsafe(30).replace("-", "").replace("_", "")


def add_key(label=""):
    key = new_key()
    entry = {
        "id": secrets.token_hex(4),
        "hash": _hash(key),
        "label": (label or "")[:40],
        "created_at": int(time.time()),
        "last_used_at": 0,
        "revoked": False,
    }
    with _lock:
        _keys.append(entry)
        save_keys()
    return key, entry


def find_key(key):
    if not key:
        return None
    h = _hash(key)
    for entry in _keys:
        if entry.get("hash") == h:
            return entry
    return None


def touch_key(entry):
    now = time.time()
    if now - float(entry.get("last_used_at") or 0) < LAST_USED_WRITE_EVERY:
        return
    with _lock:
        entry["last_used_at"] = int(now)
        try:
            save_keys()
        except Exception:
            pass


# ---------------------------------------------------------------- providers

def http_json(url, payload, headers, timeout=45):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    # some providers sit behind a CDN that refuses the default Python-urllib user agent
    req.add_header("User-Agent", "ghaith-gateway/1.0")
    req.add_header("Accept", "application/json")
    req.add_header("Content-Type", "application/json; charset=utf-8")
    for k, v in headers.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw or "{}")
        except Exception:
            body = {"raw": raw[:400]}
        return e.code, body
    except urllib.error.URLError as e:
        raise ProviderError("NETWORK", str(e.reason))
    except Exception as e:
        raise ProviderError("NETWORK", str(e))


def classify(status, body):
    msg = ""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message", ""))
        elif err:
            msg = str(err)
        if not msg:
            msg = str(body.get("message", ""))
    low = msg.lower()
    if "api key not valid" in low or "api_key_invalid" in low or "invalid api key" in low:
        return ProviderError("BAD_KEY", msg)
    if status in (401, 403):
        return ProviderError("BAD_KEY", msg)
    if status == 402 or "insufficient balance" in low:
        return ProviderError("NO_BALANCE", msg)
    if status == 429 or "quota" in low or "rate limit" in low or "resource_exhausted" in low:
        return ProviderError("QUOTA", msg)
    if status == 404 or "not found" in low or "not_found" in low:
        return ProviderError("NO_MODEL", msg)
    if status >= 500:
        return ProviderError("SERVER", msg)
    return ProviderError("BAD_REQUEST", msg)


def gemini_contents(history, message, image):
    contents = []
    for turn in history:
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        role = "user" if turn.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": text}]})
    parts = [{"text": message}]
    if image and image.get("data"):
        parts.append({"inline_data": {"mime_type": image.get("mime") or "image/jpeg",
                                      "data": image["data"]}})
    contents.append({"role": "user", "parts": parts})
    return contents


def ask_gemini(system, history, message, image):
    if not GEMINI_KEYS:
        raise ProviderError("NO_KEY", "no gemini key")
    contents = gemini_contents(history, message, image)
    last = None
    for key in GEMINI_KEYS:
        for model, thinking in GEMINI_VARIANTS:
            payload = {
                "system_instruction": {"parts": [{"text": system}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.85, "topP": 0.95, "maxOutputTokens": 1600},
            }
            if thinking == "level_low":
                payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "low"}
            status, body = http_json(GEMINI_BASE + model + ":generateContent?key=" + key, payload, {})
            if status == 200:
                try:
                    cands = body.get("candidates") or []
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    if text:
                        return text
                    last = ProviderError("EMPTY", "empty answer")
                    continue
                except Exception as e:
                    last = ProviderError("PARSE", str(e))
                    continue
            err = classify(status, body)
            last = err
            if err.code in ("BAD_KEY", "QUOTA", "NO_BALANCE"):
                break
    raise last or ProviderError("UNKNOWN", "gemini failed")


def groq_model(key):
    global _groq_model
    if _groq_model:
        return _groq_model
    status, body = http_json(GROQ_MODELS, None, {"Authorization": "Bearer " + key})
    if status != 200:
        raise classify(status, body)
    ids = [m.get("id", "") for m in (body.get("data") or [])]
    picked = None
    for want in GROQ_PREFERRED:
        if want in ids:
            picked = want
            break
    if not picked:
        for i in ids:
            low = i.lower()
            if any(x in low for x in ("whisper", "tts", "guard", "embed")):
                continue
            picked = i
            break
    if not picked:
        raise ProviderError("NO_MODEL", "no chat model")
    _groq_model = picked
    return picked


def openai_messages(system, history, message):
    msgs = [{"role": "system", "content": system}]
    for turn in history:
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        msgs.append({"role": "user" if turn.get("role") == "user" else "assistant", "content": text})
    msgs.append({"role": "user", "content": message})
    return msgs


def ask_openai_style(keys, url, model, system, history, message):
    if not keys:
        raise ProviderError("NO_KEY", "no key")
    last = None
    for key in keys:
        payload = {
            "model": model,
            "messages": openai_messages(system, history, message),
            "temperature": 0.85,
            "max_tokens": 2048,
            "stream": False,
        }
        status, body = http_json(url, payload, {"Authorization": "Bearer " + key})
        if status == 200:
            try:
                choices = body.get("choices") or []
                content = ((choices[0].get("message") or {}).get("content") or "").strip()
                if content:
                    return content
                last = ProviderError("EMPTY", "empty answer")
                continue
            except Exception as e:
                last = ProviderError("PARSE", str(e))
                continue
        err = classify(status, body)
        last = err
        if err.code in ("BAD_KEY", "QUOTA", "NO_BALANCE"):
            continue
    raise last or ProviderError("UNKNOWN", "provider failed")


def merge_code(codes):
    if not codes:
        return "UNKNOWN"
    if all(c == "BAD_KEY" for c in codes):
        return "BAD_KEY"
    for wanted in ("QUOTA", "NO_BALANCE", "NETWORK", "TIMEOUT", "SERVER", "EMPTY", "BAD_REQUEST"):
        if wanted in codes:
            return wanted
    return codes[-1]


FRIENDLY = {
    "QUOTA": "الحد المجاني خلص دلوقتي. استنى دقيقة وجرب تاني.",
    "NO_BALANCE": "المفاتيح المحفوظة خلص رصيدها.",
    "BAD_KEY": "المفاتيح على السيرفر مش مقبولة.",
    "NETWORK": "السيرفر مش قادر يوصل للخدمة. جرب تاني.",
    "TIMEOUT": "الخدمة اتأخرت في الرد. جرب تاني.",
    "NO_KEY": "السيرفر مش متظبط بمفاتيح.",
    "EMPTY": "الرد رجع فاضي. جرب تاني.",
    "SERVER": "الخدمة عليها ضغط دلوقتي. جرب تاني بعد شوية.",
}


def answer(system, history, message, image):
    codes = []
    try:
        return ask_gemini(system, history, message, image), "gemini"
    except ProviderError as e:
        codes.append(e.code)
    if image:
        raise ProviderError(merge_code(codes), "image needs gemini")
    try:
        model = groq_model(GROQ_KEYS[0]) if GROQ_KEYS else None
    except ProviderError as e:
        model = None
        codes.append(e.code)
    if model:
        candidates = [model] + [m for m in GROQ_PREFERRED if m != model]
        for candidate in candidates:
            try:
                return ask_openai_style(GROQ_KEYS, GROQ_CHAT, candidate, system, history, message), "groq"
            except ProviderError as e:
                codes.append(e.code)
                if e.code not in ("EMPTY", "NO_MODEL", "BAD_REQUEST"):
                    break
    try:
        return ask_openai_style(DEEPSEEK_KEYS, DEEPSEEK_CHAT, DEEPSEEK_MODEL, system, history, message), "deepseek"
    except ProviderError as e:
        codes.append(e.code)
    raise ProviderError(merge_code(codes), "all providers failed")


# ---------------------------------------------------------------- http layer

def _same(a, b):
    if not a or not b or len(a) != len(b):
        return False
    diff = 0
    for x, y in zip(a, b):
        diff |= ord(x) ^ ord(y)
    return diff == 0


def _rate_ok(bucket, ident, limit):
    now = time.time()
    with _lock:
        q = bucket.get(ident)
        if q is None:
            q = deque()
            bucket[ident] = q
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
    return True


def _fmt(ts):
    if not ts:
        return "—"
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(int(ts))) + " UTC"


PAGE_HEAD = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>مفاتيح غيث</title>
<style>
 body{font-family:system-ui,-apple-system,"Segoe UI",Tahoma,sans-serif;background:#0b0d0c;color:#ecf1ee;margin:0;padding:28px}
 .wrap{max-width:760px;margin:0 auto}
 h1{font-size:22px;margin:0 0 6px}
 p.sub{color:#98a39e;font-size:13px;margin:0 0 22px}
 .card{background:#141816;border:1px solid rgba(255,255,255,.14);border-radius:16px;padding:18px;margin-bottom:16px}
 table{width:100%;border-collapse:collapse;font-size:13px}
 th,td{text-align:right;padding:10px 6px;border-bottom:1px solid rgba(255,255,255,.08)}
 th{color:#98a39e;font-weight:600}
 code{font-family:ui-monospace,Menlo,monospace;background:#1b201d;padding:6px 8px;border-radius:8px;display:inline-block;word-break:break-all}
 button{background:#3fcf8e;color:#06251a;border:0;border-radius:10px;padding:10px 16px;font-size:14px;font-weight:700;cursor:pointer}
 button.ghost{background:transparent;color:#f0736a;border:1px solid rgba(240,115,106,.5);font-weight:600}
 .ok{background:rgba(63,207,142,.12);border:1px solid rgba(63,207,142,.45);border-radius:12px;padding:14px;margin-bottom:16px}
 .tag{font-size:11px;color:#98a39e}
</style></head><body><div class="wrap">"""

PAGE_TAIL = "</div></body></html>"


class Handler(BaseHTTPRequestHandler):
    server_version = "ghaith-gateway"
    sys_version = ""

    def log_message(self, fmt, *args):
        print("%s %s" % (self.command, self.path))

    def _send(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _html(self, status, page):
        body = page.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _ip(self):
        fwd = self.headers.get("X-Forwarded-For", "")
        if fwd:
            return fwd.split(",")[0].strip()
        return self.client_address[0]

    def _admin_ok(self):
        if not ADMIN_PASSWORD:
            return False
        header = self.headers.get("Authorization", "")
        if not header.startswith("Basic "):
            return False
        try:
            raw = b64decode(header[6:]).decode("utf-8")
        except Exception:
            return False
        user, _, pw = raw.partition(":")
        return _same(pw, ADMIN_PASSWORD)

    def _need_auth(self):
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="ghaith"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ---------------- GET

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "keys": len([k for k in _keys if not k.get("revoked")]),
                             "gemini": len(GEMINI_KEYS), "groq": len(GROQ_KEYS),
                             "deepseek": len(DEEPSEEK_KEYS)})
            return
        if self.path.startswith("/admin"):
            if not self._admin_ok():
                self._need_auth()
                return
            self._html(200, self._admin_page())
            return
        self._send(404, {"error": "not found"})

    def _admin_page(self, fresh=None):
        rows = []
        for entry in sorted(_keys, key=lambda e: e.get("created_at", 0), reverse=True):
            state = "ملغي" if entry.get("revoked") else "شغال"
            action = "" if entry.get("revoked") else (
                '<form method="post" action="/admin/revoke" style="margin:0">'
                '<input type="hidden" name="id" value="%s">'
                '<button class="ghost" type="submit">إلغاء</button></form>' % html.escape(entry.get("id", "")))
            rows.append(
                "<tr><td><code>%s</code><div class='tag'>%s</div></td>"
                "<td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                    html.escape(entry.get("id", "")),
                    html.escape(entry.get("label", "") or "بدون اسم"),
                    _fmt(entry.get("created_at")),
                    _fmt(entry.get("last_used_at")),
                    state, action))
        if not rows:
            rows.append("<tr><td colspan='5' class='tag'>مفيش مفاتيح لسه.</td></tr>")

        fresh_block = ""
        if fresh:
            fresh_block = ('<div class="ok"><strong>المفتاح الجديد (هيتعرض مرة واحدة بس):</strong><br>'
                           '<code>%s</code><p class="tag">انسخه دلوقتي وحطه في التطبيق. مش هينفع تشوفه تاني.</p></div>'
                           % html.escape(fresh))

        return (PAGE_HEAD + "<h1>مفاتيح غيث</h1>"
                "<p class='sub'>المفاتيح مخزنة مشفرة (SHA-256)، والمفتاح نفسه بيظهر مرة واحدة وقت إنشائه.</p>"
                + fresh_block +
                '<div class="card"><form method="post" action="/admin/new">'
                '<input name="label" placeholder="اسم اختياري للمفتاح" '
                'style="padding:10px;border-radius:10px;border:1px solid rgba(255,255,255,.18);'
                'background:#1b201d;color:#ecf1ee;margin-left:8px">'
                '<button type="submit">اعمل مفتاح جديد</button></form></div>'
                '<div class="card"><table><tr><th>المفتاح</th><th>اتعمل</th><th>آخر استخدام</th>'
                "<th>الحالة</th><th></th></tr>" + "".join(rows) + "</table></div>"
                "<p class='sub'>%d مفتاح شغال · %d مفاتيح Gemini · %d Groq · %d DeepSeek</p>"
                % (len([k for k in _keys if not k.get("revoked")]), len(GEMINI_KEYS),
                   len(GROQ_KEYS), len(DEEPSEEK_KEYS))
                + PAGE_TAIL)

    # ---------------- POST

    def do_POST(self):
        if self.path.startswith("/admin/"):
            if not self._admin_ok():
                self._need_auth()
                return
            self._admin_post()
            return
        if self.path != "/chat":
            self._send(404, {"error": "not found"})
            return
        supplied = self.headers.get("X-Client-Key", "")
        entry = find_key(supplied)
        if entry is None or entry.get("revoked"):
            self._send(401, {"error": "unauthorized", "reply": None})
            return
        if not _rate_ok(_rate_ip, self._ip(), RATE_PER_MINUTE):
            self._send(429, {"error": "too many requests", "reply": None})
            return
        if not _rate_ok(_rate_key, entry.get("id", ""), KEY_RATE_PER_MIN):
            self._send(429, {"error": "too many requests", "reply": None})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except Exception:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._send(413, {"error": "bad size"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send(400, {"error": "bad json"})
            return

        message = (payload.get("message") or "").strip()
        if not message:
            self._send(400, {"error": "empty message"})
            return
        if len(message) > MAX_MESSAGE:
            message = message[:MAX_MESSAGE]
        history = payload.get("history") or []
        if not isinstance(history, list):
            history = []
        history = [h for h in history if isinstance(h, dict)][-MAX_HISTORY:]
        image = payload.get("image")
        if not isinstance(image, dict):
            image = None
        system = (payload.get("system") or "").strip()[:4000]

        touch_key(entry)
        try:
            reply, provider = answer(system, history, message, image)
            self._send(200, {"reply": reply, "provider": provider})
        except ProviderError as e:
            self._send(503, {"reply": None,
                             "error": FRIENDLY.get(e.code, "حصلت مشكلة. جرب تاني."),
                             "code": e.code})
        except Exception:
            self._send(500, {"reply": None, "error": "حصلت مشكلة. جرب تاني.", "code": "UNKNOWN"})

    def _admin_post(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except Exception:
            length = 0
        raw = self.rfile.read(min(length, 4096)).decode("utf-8") if length else ""
        form = {}
        for pair in raw.split("&"):
            if "=" in pair:
                k, v = pair.split("=", 1)
                form[k] = urllib.parse.unquote_plus(v)

        if self.path == "/admin/new":
            key, _entry = add_key(form.get("label", ""))
            self._html(200, self._admin_page(fresh=key))
            return
        if self.path == "/admin/revoke":
            wanted = form.get("id", "")
            with _lock:
                for entry in _keys:
                    if entry.get("id") == wanted:
                        entry["revoked"] = True
                save_keys()
            self._html(200, self._admin_page())
            return
        self._send(404, {"error": "not found"})


def main():
    if not ADMIN_PASSWORD:
        print("ADMIN_PASSWORD is not set - refusing to start")
        raise SystemExit(1)
    if not (GEMINI_KEYS or GROQ_KEYS or DEEPSEEK_KEYS):
        print("no provider keys set - refusing to start")
        raise SystemExit(1)
    load_keys()
    if BOOTSTRAP_KEY:
        if find_key(BOOTSTRAP_KEY) is None:
            entry = {
                "id": secrets.token_hex(4),
                "hash": _hash(BOOTSTRAP_KEY),
                "label": "bootstrap",
                "created_at": int(time.time()),
                "last_used_at": 0,
                "revoked": False,
            }
            with _lock:
                _keys.append(entry)
                save_keys()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print("listening on :%d (keys=%d gemini=%d groq=%d deepseek=%d)" %
          (PORT, len(_keys), len(GEMINI_KEYS), len(GROQ_KEYS), len(DEEPSEEK_KEYS)))
    server.serve_forever()


if __name__ == "__main__":
    main()
