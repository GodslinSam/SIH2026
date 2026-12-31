import streamlit as st


def show_sources(
    sources: list
):

    if not sources:
        return

    with st.expander(
        "📚 Retrieved NCERT sources"
    ):

        st.caption("Retrieved references support grounding; they are not independent verification of every generated claim.")
        for index, source in enumerate(
            sources,
            start=1
        ):

            filename = source.get(
                "source_file",
                "NCERT"
            )

            page = source.get(
                "page"
            )

            if page is not None:

                st.caption(
                    f"{index}. {filename} "
                    f"— PDF page {page + 1}"
                )

            else:

                st.caption(
                    f"{index}. {filename}"
                )