"""Lance la demonstration : l'IDS demarre et le tableau de bord s'ouvre dans le navigateur.
Starts the demo: the IDS starts and the dashboard opens in the browser.
    python demo.py
Puis, dans un second terminal / then, in a second terminal:
    python red/attaquer.py
"""
import runpy
import subprocess
import sys
import threading
import urllib.request
import webbrowser

URL = "http://127.0.0.1:8600"


def open_when_ready():
    for _ in range(120):
        try:
            urllib.request.urlopen(URL, timeout=1)
            return webbrowser.open(URL)
        except OSError:
            threading.Event().wait(0.5)


threading.Thread(target=open_when_ready, daemon=True).start()
ids = subprocess.Popen([sys.executable, "-X", "utf8", "blue/ids.py"])      # l'IDS qui sera attaque / the IDS under attack
try:
    runpy.run_path("dashboard/serveur.py", run_name="__main__")
finally:
    ids.terminate()
