import streamlit.components.v1 as components


def inject_focus_integrity_detector():

    """
    Activates browser visibility monitoring.

    This is used ONLY during the independent assessment.
    """

    components.html(
        """
        <script>

        (function () {

            function reportViolation() {

                const baseUrl =
                    window.parent.location.href
                    .split("?")[0];

                window.parent.location.href =
                    baseUrl +
                    "?focus_violation=true";

            }

            document.addEventListener(
                "visibilitychange",
                function () {

                    if (
                        document.visibilityState
                        === "hidden"
                    ) {

                        reportViolation();
                    }

                }
            );

            window.addEventListener(
                "blur",
                function () {

                    reportViolation();

                }
            );

        })();

        </script>
        """,
        height=0,
        width=0,
    )