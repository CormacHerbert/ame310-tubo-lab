"""Streamlit entry point:  streamlit run app.py

Turbocharged Aircraft Piston Engine Virtual Lab (AME 310 final project).
The thermodynamic model lives in the ``turbolab`` package and has no Streamlit
dependency; this file only builds the navigation.
"""

import streamlit as st

st.set_page_config(page_title="Turbo Lab · AME 310", page_icon=":material/cyclone:", layout="wide",
                   initial_sidebar_state="expanded")

import turbolab.viz.theme  # noqa: E402,F401  (registers the plotly template)
from turbolab.ui import nav  # noqa: E402
from turbolab.ui.pages import (compare_page, home, investigations_page, lab, missions_page,  # noqa: E402
                               theory_page)

nav.PAGES = {
    "home": st.Page(home.render, title="Home", icon=":material/home:", url_path="home", default=True),
    "lab": st.Page(lab.render, title="Free Play Lab", icon=":material/science:", url_path="lab"),
    "missions": st.Page(missions_page.render, title="Missions", icon=":material/flag:", url_path="missions"),
    "compare": st.Page(compare_page.render, title="Compare", icon=":material/compare_arrows:", url_path="compare"),
    "investigations": st.Page(investigations_page.render, title="Investigations", icon=":material/query_stats:",
                              url_path="investigations"),
    "theory": st.Page(theory_page.render, title="Theory & Validation", icon=":material/menu_book:", url_path="theory"),
}
st.navigation(list(nav.PAGES.values()), position="top").run()
