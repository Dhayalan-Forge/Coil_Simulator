# 5-coil plus field simulator: run it locally

Files
- index.html          the page (coil, bot and steel plate inputs, field map, section, force along the path,
                      animated bot motion, tables)
- model.js            the field model (same physics and JSON keys as plus_field.py)
- plus_field.py.txt   copy of the Python script, shown in the page's code panel

Run
1. Open a terminal in this folder.
2. Start a local web server (Python 3 is enough):
       python -m http.server 8000
3. Open http://localhost:8000 in a browser.

Notes
- Opening index.html directly (file://) also works for the simulator itself;
  only the Python code panel needs the server, because browsers block fetch() from file://.
- The page loads two Google Fonts (Inter, Space Grotesk). Offline it falls back to system fonts.
- No build step, no npm packages. Everything runs in the browser.
- To check the model in Node: node -e "const M=require('./model.js'); const p=new M.Platform({}); console.log(p.field(0,0,p.z_top+0.007))"
  This prints the field (Tesla) 7 mm above the centre coil, bot magnets included.

Python version (also runs the path study and saves plus_field_path.png)
    pip install numpy scipy matplotlib
    python plus_field.py                 (defaults)
    python plus_field.py my_config.json  (JSON from the page's "Copy config" box)

Steel plate and motion
- The steel plate under the coils is on by default (0.5 mm, relative permeability 500). Untick
  "Steel plate in the simulation" to remove it, or set "plate": false in the JSON.
- A 0.5 mm plate saturates near the cores above about 2 A. With the saturation option on, the
  plate's effect is reduced to match. Plates of 2 mm and thicker stay unsaturated up to about 6 A.
- "Run path study" now ends by releasing the bot at rest at the start coil and moving it with
  m a = push - rolling friction x (weight + magnetic down pull). The map follows the bot and the coils
  switch as it moves. Moved mass and rolling friction are inputs. "Play motion again" replays it.

