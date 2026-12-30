# Milestone 0.5 coil row simulator: run it locally

Files
- index.html            the page
- app.js                drawing, controls and bot motion
- model.js              the field and force model (same physics and JSON keys as line_field.py)
- line_field.py.txt     the Python version, shown in the page's code panel

Run
1. Open a terminal in this folder and run: python -m http.server 8000
2. Open http://localhost:8000 in a browser.
Opening index.html directly also works, except for the Python code panel.

Defaults: 10 coils at 32 mm pitch, 30 x 30 x 20 mm, 3 mm flange, about 165 turns (estimated from the measured 0.34 ohm),
10 mm iron cores, 0.5 mm steel plate, 5 ferrite Halbach blocks of 30 x 20 x 30 mm, 5 mm gap, 3 A, 1 kg bot + 2 kg payload.

Check the model in Node:
  node -e "const M=require('./model.js');const p=new M.Platform({});console.log(Math.min(...p.pathStudy().f_fwd))"
prints the weakest push between coil 3 and coil 8, about 4.61 N.

Python version: save line_field.py.txt as line_field.py, then
  pip install numpy scipy
  python line_field.py                 (defaults, takes under a minute)
  python line_field.py my_config.json  (JSON from the page's "Copy config" box)

This copy of line_field.py differs from ../line_study/line_field.py in two ways: it has the command line above, and the plate
saturation check looks under the coil that is driven (the original looks under coil 3 while driving coil 6).

The earlier 5-coil plus version of the site is in ../web_5coil_plus/.
