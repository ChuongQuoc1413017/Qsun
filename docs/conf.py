# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Sphinx configuration of the Qsun documentation website
    build locally : sphinx-build -b html docs docs/_build/html      (from the repository root)
    online        : .github/workflows/docs.yml builds it and publishes it on GitHub Pages
"""
import os
import re
import sys
from sphinx.util import rst

sys.path.insert(0, os.path.abspath('..'))                  # import Qsun from the repository, no install needed
import Qsun

project = 'Qsun'
author = 'Q. C. Nguyen, L. B. Ho, L. Nguyen Tran, H. Q. Nguyen'
copyright = '2021-2026, ' + author
release = Qsun.__version__
version = release

# Updated on Tuesday Dec 22, 2026: sphinx_design (cards, tabs) and sphinx_copybutton, one API page per sub-package
extensions = ['sphinx_design', 'sphinx_copybutton',
              'sphinx.ext.autodoc', 'sphinx.ext.autosummary', 'sphinx.ext.mathjax', 'sphinx.ext.viewcode',
              'sphinx.ext.githubpages']
autodoc_default_options = {'members': True, 'undoc-members': False, 'show-inheritance': True}
autodoc_member_order = 'bysource'
autodoc_mock_imports = ['numba', 'cupy']                    # optional backends
autosummary_generate = False
suppress_warnings = ['autodoc', 'docutils']               # docstrings are plain text, not reStructuredText
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

highlight_language = 'python'
pygments_dark_style = 'github-dark'
autodoc_preserve_defaults = True                            # dtype=complex and not dtype=<class 'complex'>
toc_object_entries_show_parents = 'hide'
copybutton_exclude = '.linenos, .gp, .go'

html_theme = 'furo'
html_title = f'Qsun {release}'
html_logo = '_static/logo.svg'
html_favicon = '_static/logo.svg'
html_static_path = ['_static']
html_css_files = ['custom.css']
html_baseurl = 'https://chuongquoc1413017.github.io/Qsun/'
html_copy_source = False
html_show_sphinx = False
html_theme_options = {
    'source_repository': 'https://github.com/ChuongQuoc1413017/Qsun/',
    'source_branch': 'main',
    'source_directory': 'docs/',
    'light_css_variables': {'color-brand-primary': '#a84f00', 'color-brand-content': '#a84f00',
                            'color-brand-visited': '#a84f00', 'color-sidebar-link-text': '#3d4148',
                            'color-sidebar-link-text--top-level': '#3d4148',
                            'color-api-name': '#a84f00', 'color-api-pre-name': '#5f6670',
                            'sd-color-primary': '#a84f00', 'sd-color-primary-highlight': '#873f00'},
    'dark_css_variables': {'color-brand-primary': '#f5b04c', 'color-brand-content': '#f5b04c',
                           'color-brand-visited': '#f5b04c', 'color-sidebar-link-text': '#c5c9d0',
                           'color-sidebar-link-text--top-level': '#c5c9d0',
                           'color-api-name': '#f5b04c', 'color-api-pre-name': '#9aa1ab',
                           'sd-color-primary': '#f5b04c', 'sd-color-primary-highlight': '#ffc874',
                           'sd-color-primary-text': '#1a1a1a'},
    'footer_icons': [{'name': 'GitHub', 'url': 'https://github.com/ChuongQuoc1413017/Qsun', 'class': '',
                      'html': '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">'
                              '<path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17'
                              '.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15'
                              '-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78'
                              '-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82'
                              '.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12'
                              '.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01'
                              ' 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path></svg>'}]}

_DAY = r'(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day '
_CREATED = re.compile(r'^\s*(Created on .*|@author: .*)$')
_UPDATED = re.compile(r'^(\s*)Updated on (?:' + _DAY + r')?(\w+ \d+, \d+)(: ?(.*))?$')

def _keep_layout(app, what, name, obj, options, lines):
    """Qsun docstrings are aligned plain text (tables of functions, formulas): show them as written, without the lines
    'Created on' and '@author'; 'Updated on <day> <date>: text' becomes 'Changed <date>: text'"""
    text = []
    for line in lines:
        if _CREATED.match(line):
            continue
        found = _UPDATED.match(line)
        if found:
            if not found.group(4):                          # a date alone says nothing to the reader
                continue
            line = f'{found.group(1)}Changed {found.group(2)}: {found.group(4)}'
        text.append(line)
    while text and not text[0].strip():
        text.pop(0)
    while text and not text[-1].strip():
        text.pop()
    if len(text) == 1 and what != 'module':
        lines[:] = [rst.escape(text[0].strip()), '']
    elif text:
        lines[:] = ['.. code-block:: text', ''] + ['    ' + l for l in text] + ['']
    else:
        lines[:] = []

def setup(app):
    app.connect('autodoc-process-docstring', _keep_layout)
