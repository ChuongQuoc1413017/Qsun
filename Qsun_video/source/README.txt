Source of Qsun_introduction.mp4 (macOS, Google Chrome, Node 22 or later, Python with NumPy). Run in this folder:

  node render.mjs frames 30                                  6750 frames (1 GB, delete them afterwards), drawn by scenes.js
  python3 music.py                                           music.wav
  swiftc -O encode.swift -o encode
  ./encode frames music.wav ../Qsun_introduction.mp4 30

Texts and timing: scenes.js (S = start of each scene in seconds). Results of Qsun shown in the plots: data.js.
To see one frame: node render.mjs test 30 24.5
