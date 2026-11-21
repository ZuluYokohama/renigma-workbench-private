"""Desktop entry point and isolated packaged worker launcher."""
import argparse
import os
from pathlib import Path
import runpy
import socket
import sys
import threading
import time


def main():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    sys.path.insert(0, str(root))
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        sys.argv = [str(root / "backend" / "worker.py"), *sys.argv[2:]]
        runpy.run_path(sys.argv[0], run_name="__main__")
        return
    parser = argparse.ArgumentParser(description="Private Renigma research workbench")
    parser.add_argument("--browser", action="store_true", help="Open the local browser interface")
    parser.add_argument("--serve", action="store_true", help="Serve locally without opening a window")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-desktop", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.data_dir:
        os.environ["RENIGMA_DATA_DIR"] = str(args.data_dir.resolve())
    from backend.paths import initialize
    initialize()
    if args.self_test:
        from backend.gpu import capabilities
        import json
        print(json.dumps({"root": str(root), "gpu": capabilities(), "ready": True}))
        return
    import uvicorn
    from backend.server import app
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    if args.serve:
        print(url, flush=True)
        server.run()
        return
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        if not thread.is_alive():
            raise RuntimeError("The local service failed to start")
        time.sleep(0.05)
    if args.browser:
        import webbrowser
        webbrowser.open(url)
        print(url, flush=True)
        try:
            thread.join()
        except KeyboardInterrupt:
            server.should_exit = True
        return
    import webview
    window = webview.create_window("Renigma Workbench", url, width=1440, height=960, min_size=(1000, 680))
    if args.smoke_desktop:
        def verify_desktop():
            import json
            from backend.paths import STATE
            proof = {"passed": False, "renderer": "edgechromium"}
            try:
                for _ in range(100):
                    document = window.evaluate_js("({title:document.title, headings:Array.from(document.querySelectorAll('h1')).map(x=>x.textContent), buttons:document.querySelectorAll('button').length, body:document.body.innerText.slice(0,3000)})")
                    if (document and document.get("headings") and document.get("buttons", 0) > 5
                            and "Local service connected" in document.get("body", "")):
                        proof.update(passed=True, document=document)
                        break
                    time.sleep(0.1)
            except Exception as error:
                proof["error"] = str(error)
            finally:
                (STATE / "desktop-smoke.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
                window.destroy()
        window.events.loaded += verify_desktop
    try:
        webview.start(gui="edgechromium")
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    if args.smoke_desktop:
        import json
        from backend.paths import STATE
        if not json.loads((STATE / "desktop-smoke.json").read_text(encoding="utf-8"))["passed"]:
            raise RuntimeError("The desktop renderer did not reach the connected workbench")


if __name__ == "__main__":
    main()
