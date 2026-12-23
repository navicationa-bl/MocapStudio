#!/bin/bash
# Builds MocapStudio-Kurulum.exe on Linux. Needs: uv, makensis (NSIS), x86_64-w64-mingw32-gcc.
# usage: paketle.sh <empty work folder> <output.exe>
set -euo pipefail
K=$(cd "$(dirname "$0")" && pwd); A=$(dirname "$K"); W=$(realpath -m "$1"); OUT=$(realpath -m "$2"); mkdir -p "$W"; cd "$W"
V=$(sed -n "s/^__version__ = '\(.*\)'/\1/p" "$A/mocapstudio/__init__.py"); echo "sürüm $V"
CC=$(command -v x86_64-w64-mingw32-gcc-win32 || command -v x86_64-w64-mingw32-gcc)

# 1. Windows Python and packages (kept in the work folder, downloaded once)
if [ ! -d py ]; then UV_PYTHON_INSTALL_DIR=$W/py uv python install cpython-3.12-windows-x86_64-none --no-bin; fi
if [ ! -d site ]; then uv pip install --python-platform x86_64-pc-windows-msvc --python-version 3.12 --only-binary :all: --target site -r "$K/gereksinimler.txt"; fi

# 2. program folder without parts that are never used
rm -rf app; mkdir -p app/python; cp -r py/cpython-3.12*-windows-x86_64-none/* app/python/; cd app/python
rm -rf Lib/test Lib/idlelib Lib/tkinter Lib/ensurepip Lib/turtledemo tcl include libs Scripts Lib/site-packages/* DLLs/_tkinter.pyd DLLs/tcl* DLLs/tk* python python3 python3.12 BUILD; find . -name "*.pdb" -delete
P=Lib/site-packages; mkdir -p $P; cp -r "$W"/site/* $P/; cd $P; rm -rf bin sympy sympy-* mpmath mpmath-* isympy.py share
cd PySide6; rm -f *.exe *.pyi; rm -rf qml translations metatypes resources typesystems include lib glue support doc scripts QtAsyncio
ls | grep -i -E "Quick|Qml|Designer|Help|Test|Sql|Labs|Xml|Concurrent|Print|DBus|UiTools|Network|Pdf|Shader|Lottie" | xargs rm -rf; cd ..
rm -rf scipy/*/tests scipy/*/*/tests numpy/*/tests numpy/tests matplotlib/tests matplotlib/mpl-data/sample_data; find . \( -name "*.pyi" -o -name "*.lib" \) -delete
cd "$W/app"; cp -r "$A/mocapstudio" "$A/eklentiler" "$A/LISANSLAR" "$A/KILAVUZ.html" "$K/yakala.cmd" .; cp python/LICENSE.txt LISANSLAR/Python_PSF.txt; find . -name __pycache__ -prune -exec rm -rf {} +

# 3. launcher and installer
cd "$K"; x86_64-w64-mingw32-windres "-DSURUM=\\\"$V\\\"" "-DSURUM_SAYI=${V//./,},0" baslat.rc -O coff -o "$W/rc.o"; "$CC" -Os -s -municode -mwindows baslat.c "$W/rc.o" -o "$W/app/MocapStudio.exe"
makensis -V2 -DSURUM="$V" -DKAYNAK="$W/app" -DCIKTI="$OUT" kurulum.nsi; ls -la "$OUT"
