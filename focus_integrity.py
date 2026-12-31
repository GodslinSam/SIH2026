"""Best-effort, local visibility reminders; no automatic cheating accusation."""
import json
import streamlit as st
import streamlit.components.v1 as components


def focus_reminder_html(run_id: str) -> str:
    # Only hidden-tab events; blur events also occur during normal interaction.
    # Keep the local count if the component is re-rendered, where browser
    # session storage is available. Do not navigate/reload the Streamlit page.
    key = json.dumps("elenchus-visibility-" + run_id).replace("<", "\\u003c")
    return """
    <div id="focus-status" role="status" style="font:14px system-ui;color:#8a6b28">
      Focus reminder: try to remain on this assessment page.
    </div>
    <script>
    (() => {
      const key = """ + key + """;
      let count = 0;
      try { count = Number(sessionStorage.getItem(key)) || 0; } catch (_) {}
      const status = document.getElementById("focus-status");
      function show() {
        status.textContent = count
          ? "Visibility changes detected locally: " + count + ". Your progress is preserved."
          : "Focus reminder: try to remain on this assessment page.";
      }
      document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "hidden") {
          count += 1;
          try { sessionStorage.setItem(key, String(count)); } catch (_) {}
        }
        show();
      });
      show();
    })();
    </script>
    """


def inject_focus_integrity_detector(run_id: str):
    markup = focus_reminder_html(run_id)
    if hasattr(st, "iframe"):
        st.iframe(markup, height=38)
    else:
        components.html(markup, height=38)
