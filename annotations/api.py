#!/usr/bin/env python3
"""Minimal API server for the multi-level annotation editor.

Usage:
    python3 api.py          # starts on http://localhost:8787
    python3 api.py 9000     # custom port
"""

import http.server
import json
import os
import re
import sys
import urllib.parse

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8787
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LEVELS = ['L1', 'L1b', 'L2', 'L3']
LANG_DIRS = ['javascript', 'python']
SAFE_SNIPPET_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class Handler(http.server.SimpleHTTPRequestHandler):

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            self._serve_file("editor.html", "text/html")

        elif parsed.path == "/api/taxonomy":
            self._serve_file("taxonomy.json", "application/json")

        elif parsed.path == "/api/schema":
            self._serve_file("schema.json", "application/json")

        elif parsed.path == "/api/list":
            # List snippets (not individual level files)
            snippets = []
            for lang in LANG_DIRS:
                lang_dir = os.path.join(BASE_DIR, lang)
                if not os.path.isdir(lang_dir):
                    continue
                seen = set()
                for f in sorted(os.listdir(lang_dir)):
                    if not f.endswith(".json") or "linkage" in f or ".bak" in f:
                        continue
                    # Extract snippet base: JavaScript_136 from JavaScript_136_L0.json
                    parts = f.rsplit("_", 1)
                    level_part = parts[-1].replace(".json", "") if len(parts) == 2 else ""
                    if level_part not in ["L0", "L1", "L1b", "L2", "L3"]:
                        continue
                    snippet_base = parts[0]
                    if snippet_base in seen:
                        continue
                    seen.add(snippet_base)

                    # Load L0 to get annotation stats
                    l0_path = os.path.join(lang_dir, f"{snippet_base}_L0.json")
                    ann_count = 0
                    mapped_levels = 0
                    total_possible = 0
                    status = "not_started"
                    try:
                        with open(l0_path, "r") as fh:
                            data = json.load(fh)
                        anns = data.get("annotations", [])
                        ann_count = len(anns)
                        for a in anns:
                            ls = a.get("level_spans", {})
                            for lv in LEVELS:
                                total_possible += 1
                                if ls.get(lv):
                                    mapped_levels += 1
                        file_status = data.get("status", "")
                        if file_status == "done":
                            status = "done"
                        elif ann_count > 0:
                            status = "in_progress"
                    except Exception:
                        pass

                    snippets.append({
                        "snippet": f"{lang}/{snippet_base}",
                        "status": status,
                        "ann_count": ann_count,
                        "mapped": mapped_levels,
                        "total": total_possible,
                    })
            self._json_response(snippets)

        elif parsed.path == "/api/load":
            # Load a snippet: ?snippet=javascript/JavaScript_136
            snippet = qs.get("snippet", [None])[0]
            if not snippet:
                self._error(400, "Missing ?snippet= parameter")
                return

            try:
                lang_dir, snippet_base, l0_path = self._parse_snippet(snippet)
            except ValueError as e:
                self._error(400, str(e))
                return

            if not os.path.isfile(l0_path):
                self._error(404, "L0 file not found")
                return
            try:
                with open(l0_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except json.JSONDecodeError:
                self._error(422, "Corrupt JSON in L0 file")
                return
            except OSError as e:
                self._error(500, f"Failed to read L0 file: {e}")
                return

            # Load sibling codes (L1, L1b, L2, L3)
            sibling_codes = {}
            for level in LEVELS:
                sib_path = os.path.join(BASE_DIR, lang_dir, f"{snippet_base}_{level}.json")
                if os.path.isfile(sib_path):
                    try:
                        with open(sib_path, "r", encoding="utf-8") as sf:
                            sib_data = json.load(sf)
                            sibling_codes[level] = sib_data.get("code", "")
                    except Exception:
                        pass

            data["_sibling_codes"] = sibling_codes
            data["_snippet"] = snippet
            self._json_response(data)

        else:
            self._error(404, "Not found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/save":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._error(400, "Invalid Content-Length")
                return
            try:
                body = json.loads(self.rfile.read(length))
            except json.JSONDecodeError:
                self._error(400, "Invalid JSON body")
                return

            if not isinstance(body, dict):
                self._error(400, "Request body must be an object")
                return
            snippet = body.get("snippet")
            data = body.get("data")
            if not snippet or not isinstance(data, dict):
                self._error(400, "Missing snippet or data")
                return

            try:
                _lang_dir, _snippet_base, l0_path = self._parse_snippet(snippet)
            except ValueError as e:
                self._error(400, str(e))
                return

            # Remove internal fields before saving
            data.pop("_sibling_codes", None)
            data.pop("_snippet", None)

            try:
                self._write_json_atomic(l0_path, data)
            except OSError as e:
                self._error(500, f"Failed to save file: {e}")
                return
            self._json_response({"status": "ok", "snippet": snippet})

        elif parsed.path == "/api/status":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._error(400, "Invalid Content-Length")
                return
            try:
                body = json.loads(self.rfile.read(length))
            except json.JSONDecodeError:
                self._error(400, "Invalid JSON body")
                return
            if not isinstance(body, dict):
                self._error(400, "Request body must be an object")
                return
            snippet = body.get("snippet")
            status = body.get("status", "")
            if not snippet:
                self._error(400, "Missing snippet")
                return

            try:
                _lang_dir, _snippet_base, l0_path = self._parse_snippet(snippet)
            except ValueError as e:
                self._error(400, str(e))
                return

            if not os.path.isfile(l0_path):
                self._error(404, f"File not found")
                return
            try:
                with open(l0_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except json.JSONDecodeError:
                self._error(422, "Corrupt JSON in L0 file")
                return
            except OSError as e:
                self._error(500, f"Failed to read file: {e}")
                return
            if status:
                data["status"] = status
            else:
                data.pop("status", None)
            try:
                self._write_json_atomic(l0_path, data)
            except OSError as e:
                self._error(500, f"Failed to save file: {e}")
                return
            self._json_response({"status": "ok", "snippet": snippet, "new_status": status})

        else:
            self._error(404, "Not found")

    # --- helpers ---
    def _serve_file(self, name, content_type):
        path = os.path.join(BASE_DIR, name)
        with open(path, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", len(content))
        self.end_headers()
        self.wfile.write(content)

    def _json_response(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, msg):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        body = json.dumps({"error": msg}).encode()
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(f"[api] {args[0]}")

    def _parse_snippet(self, snippet):
        if not isinstance(snippet, str):
            raise ValueError("Invalid snippet format")
        parts = snippet.split("/")
        if len(parts) != 2:
            raise ValueError("Invalid snippet format, expected lang/Name")
        lang_dir, snippet_base = parts
        if lang_dir not in LANG_DIRS:
            raise ValueError("Invalid language directory")
        if not SAFE_SNIPPET_RE.match(snippet_base):
            raise ValueError("Invalid snippet name")
        lang_root = os.path.realpath(os.path.join(BASE_DIR, lang_dir))
        l0_path = os.path.realpath(os.path.join(lang_root, f"{snippet_base}_L0.json"))
        if not l0_path.startswith(lang_root + os.sep):
            raise ValueError("Invalid snippet path")
        return lang_dir, snippet_base, l0_path

    def _write_json_atomic(self, path, obj):
        tmp_path = f"{path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(obj, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == "__main__":
    import socket
    socket.getfqdn = lambda name="": "localhost"

    while True:
        try:
            server = http.server.HTTPServer(("", PORT), Handler)
            break
        except OSError as e:
            if e.errno == 98:
                print(f"Port {PORT} is in use, trying {PORT + 1}...")
                PORT += 1
            else:
                raise

    print(f"Annotation editor: http://localhost:{PORT}")
    print(f"Serving from:      {BASE_DIR}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
