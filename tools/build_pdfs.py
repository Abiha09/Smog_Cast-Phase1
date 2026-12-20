#!/usr/bin/env python3
"""Rebuild every Phase 1 PDF from results/*.csv and team_info.json.
Needs:  pip install reportlab matplotlib numpy pillow
Usage:  python tools/build_pdfs.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import doc01, doc02, doc04, doc_misc
import model as M

doc01.story(); doc02.story(); doc04.story(); doc_misc.contribution()
extra = os.environ.get("VIVA_OUT")
if extra:
    doc_misc.viva(extra)
print("PDFs written to", M.ROOT)
