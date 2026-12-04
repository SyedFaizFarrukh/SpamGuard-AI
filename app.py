"""Local Streamlit interface for the frozen SpamGuard AI model."""

import streamlit as st

from src import app_reports, predict


MAX_BATCH_SIZE = 50
MAX_BATCH_CHARACTERS = MAX_BATCH_SIZE * (predict.MAX_MESSAGE_LENGTH + 2)
EXAMPLES = {
    "Meeting reminder": "The planning meeting moved to Thursday afternoon. Please bring your notes.",
    "Family update": "Dinner is at seven. Let me know if you need a ride.",
    "Unexpected prize": "You have been selected for an exclusive cash prize. Reply now to claim your reward!",
}
LABELS = {"ham": "Likely legitimate (Ham)", "spam": "Potential spam"}
SCORE_HELP = "Positive margins favor spam. Negative margins favor ham. Margins are uncalibrated scores."


@st.cache_resource(show_spinner=False)
def cached_model(path, modified_ns, size):
    """Cache only the trusted local pipeline and reload it if the artifact changes."""
    return predict.load_model(path)


def scan_model():
    path = predict.MODEL_PATH
    try:
        artifact = path.stat()
        return cached_model(path, artifact.st_mtime_ns, artifact.st_size)
    except FileNotFoundError:
        st.error("Local model artifact missing. Generate it with **python -m src.serialize_model**.")
    except Exception:
        # Report a safe setup message if trusted local deserialization fails.
        st.error("Unable to load the local model. Regenerate it with **python -m src.serialize_model**.")
    return None


def forget_result(key):
    st.session_state.pop(key, None)


def clear_single():
    st.session_state["sms_text"] = ""
    st.session_state["example"] = None
    forget_result("single_result")


def clear_batch():
    st.session_state["batch_text"] = ""
    forget_result("batch_result")


def clear_scanners():
    clear_single()
    clear_batch()


def use_example():
    example = st.session_state["example"]
    if example:
        st.session_state["sms_text"] = EXAMPLES[example]
        forget_result("single_result")


def render_single():
    st.header("Message scanner")
    st.caption("Paste one SMS to check whether the model flags it as potential spam.")
    model = scan_model()
    with st.container(border=True):
        st.selectbox("Try a synthetic example", EXAMPLES, index=None, key="example", on_change=use_example)
        message = st.text_area(
            "SMS message", key="sms_text", height=170,
            placeholder="Paste or type a message", on_change=forget_result, args=("single_result",),
        )
        st.caption(f"{len(message):,} / {predict.MAX_MESSAGE_LENGTH:,} characters")
        submit, reset = st.columns([3, 2])
        analyse = submit.button("Analyse Message", type="primary", width="stretch", disabled=model is None)
        reset.button("Clear message", on_click=clear_single, width="stretch")
        if analyse:
            forget_result("single_result")
            try:
                predict.validate_message(message)
            except (ValueError, TypeError) as error:
                st.error(str(error))
            else:
                try:
                    st.session_state["single_result"] = predict.predict_message(model, message)
                except (ValueError, TypeError, AttributeError, RuntimeError):
                    st.error("Prediction failed. Check the local model artifact and try again.")
    result = st.session_state.get("single_result")
    if result is not None:
        with st.container(border=True):
            if result["label"] == "spam":
                st.warning(LABELS["spam"])
                st.write("Verify the sender through a trusted channel before following links or sharing information.")
            else:
                st.success(LABELS["ham"])
                st.write("Check unexpected links, requests, or attachments even when a message is classified as ham.")
            st.markdown(f"**Signed SVM margin** {result['decision_score']:+.4f}")
            st.caption(SCORE_HELP)


def parse_batch(text):
    """Ignore blank lines while retaining each original input line number."""
    if len(text) > MAX_BATCH_CHARACTERS:
        raise ValueError(f"Batch input must contain at most {MAX_BATCH_CHARACTERS:,} characters in total.")
    numbered = [(line, message) for line, message in enumerate(text.splitlines(), start=1) if message.strip()]
    if not numbered:
        raise ValueError("Enter at least one nonblank message.")
    if len(numbered) > MAX_BATCH_SIZE:
        raise ValueError(f"Enter at most {MAX_BATCH_SIZE} nonblank messages per batch.")
    for line, message in numbered:
        try:
            predict.validate_message(message)
        except ValueError as error:
            raise ValueError(f"Line {line}. {error}") from error
    return numbered


def render_batch():
    st.header("Batch scanner")
    st.caption(f"Enter one message per line. Blank lines are ignored. Maximum {MAX_BATCH_SIZE} messages "
               f"and {predict.MAX_MESSAGE_LENGTH:,} characters per message.")
    model = scan_model()
    with st.container(border=True):
        text = st.text_area("SMS messages", key="batch_text", height=200,
                            on_change=forget_result, args=("batch_result",))
        submit, reset = st.columns([3, 2])
        analyse = submit.button("Analyse Batch", type="primary", width="stretch", disabled=model is None)
        reset.button("Clear batch", on_click=clear_batch, width="stretch")
        if analyse:
            forget_result("batch_result")
            try:
                messages = parse_batch(text)
            except ValueError as error:
                st.error(str(error))
            else:
                try:
                    results = predict.predict_batch(model, [message for _, message in messages])
                    st.session_state["batch_result"] = [
                        (line, result) for (line, _), result in zip(messages, results, strict=True)
                    ]
                except (ValueError, TypeError, AttributeError, RuntimeError):
                    st.error("Batch prediction failed. Check the local model artifact and try again.")
    batch = st.session_state.get("batch_result")
    if batch is not None:
        total, ham = len(batch), sum(result["label"] == "ham" for _, result in batch)
        for column, label, count in zip(
            st.columns(3), ("Valid messages", "Predicted ham", "Predicted spam"), (total, ham, total - ham),
            strict=True,
        ):
            column.metric(label, count, border=True)
        st.table([
            {"Input line": line, "Classification": LABELS[result["label"]],
             "Signed SVM margin": f"{result['decision_score']:+.4f}"}
            for line, result in batch
        ], hide_index=True)
        st.caption(SCORE_HELP)


def main():
    st.set_page_config(page_title="SpamGuard AI", layout="centered")
    st.title("SpamGuard AI")
    sections = {
        "Message scanner": render_single, "Batch scanner": render_batch,
        "Performance": app_reports.render_performance, "About": app_reports.render_about,
    }
    section = st.radio("Section", sections, horizontal=True, key="section",
                       label_visibility="collapsed", on_change=clear_scanners)
    sections[section]()


if __name__ == "__main__":
    main()
