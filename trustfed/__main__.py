import argparse, os
from .api import create_app

p = argparse.ArgumentParser(prog="python -m trustfed")
p.add_argument("--db", default=os.environ.get("TRUSTFED_DB", "trustfed.db"))
p.add_argument("--host", default=os.environ.get("TRUSTFED_HOST", "127.0.0.1"))
p.add_argument("--port", type=int, default=int(os.environ.get("TRUSTFED_PORT", "8080")))
a = p.parse_args()
app = create_app(a.db)
if app.config["GENERATED_ADMIN_KEY"]:
    print("\nNo admin key was configured, so one was generated. SAVE IT NOW, it is shown only once:\n  %s\n" % app.config["GENERATED_ADMIN_KEY"])
print("TrustFed server on http://%s:%d  (db: %s)" % (a.host, a.port, a.db))
try:
    from waitress import serve
    serve(app, host=a.host, port=a.port)
except ImportError:
    print("(waitress not installed, using the Flask development server)")
    app.run(host=a.host, port=a.port)
