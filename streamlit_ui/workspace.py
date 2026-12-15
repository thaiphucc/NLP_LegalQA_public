"""Unified Streamlit workspace for the pilot lookup and Graph RAG chat.

The shells in ``pilot_app.py`` and ``app.py`` execute at import time, so this
module runs exactly the selected page script and never imports both.
"""

from __future__ import annotations

import streamlit as st


page = st.navigation(
    [
        st.Page("pilot_app.py", title="Tra cứu theo ngày", default=True),
        st.Page("app.py", title="Hỏi đáp Graph RAG"),
    ],
    position="top",
)
st.caption("Chuyển trang sẽ xóa tình huống hoặc cuộc trò chuyện hiện tại.")

current_page = page.url_path
previous_page = st.session_state.get("workspace_page")
if previous_page is not None and previous_page != current_page:
    for key in list(st.session_state):
        if key != "workspace_page":
            del st.session_state[key]
st.session_state["workspace_page"] = current_page

page.run()
